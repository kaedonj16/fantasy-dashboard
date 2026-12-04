"""
Rookies page HTML builder.

Returns the full body HTML for the /<platform>/<season>/<league_id>/rookies route.
Data is loaded client-side from /api/prospects/rankings so the page is fast and
the filters/sorts are instant without round-trips. The top 50 rows are also
server-rendered into the initial HTML (see the SSR section below) so search
engines and link previews see real names and grades; the client replaces
them with the full board on load.

Display model (2026-10-17): the board and modal show NO numeric grade.
They show rank (ordered by the internal grade), a band tag, and component
percentiles computed within position against the graded reference
population.

Layout: the board uses the same grammar as the site's other ranking
pages (card shell, two-row filter bar, pr-grid rows, tier dividers,
quiet header row, tinted tag chips). The modal is a single-scroll
report card (Kaedon-approved mock, 2026-11-24): a navy grade header,
an archetype band, then a rail (comparable players + class standing)
beside the main column (production-by-year chart, season lines,
grouped metric breakdown, numbered scouting notes). Band and
percentile colors use the BR Fantasy palette only: navy #122d4b and
light blue (#38bdf8 / #60a5fa) with slate for muted text; no amber,
green or purple band/bar colors. (The heavier Direction B board
treatment shipped 2026-11-22 was walked back the same day at Kaedon's
direction: it did not match the rest of the site.)
"""
from __future__ import annotations

import time as _time

# ── Server-rendered board rows (SEO shell) ──────────────────────────────────
# The board below is client-rendered from /api/prospects/rankings, which
# left the served HTML an empty shell: no prospect names for search
# engines or link previews. The top rows are now also rendered on the
# server, in the exact markup the client's rkBoardRow/rkBandDivider
# produce, from the same enriched rows the API serves (rookie_api's
# get_board_rows). On load the client fetches the full board and
# replaces #rkList wholesale, so the static rows are the initial paint
# only: no duplicate table, and sorting/filters/modal are untouched.
# Fail-soft: any data error renders the shell exactly as before (the
# loading skeleton), and a short TTL cache keeps page renders cheap.

_SSR_LIMIT = 50
_SSR_TTL_SECONDS = 600
_ssr_cache: dict = {}

_RK_BAND_COLORS = {"elite": "var(--accent)", "great": "#0ea5e9",
                   "good": "#122d4b",
                   "average": "#64748b", "day3": "#64748b"}
_RK_BAND_SHORT = {"elite": "Elite", "great": "Great", "good": "Good",
                  "average": "Average", "day3": "Day 3"}
_RK_PCT_CELLS = (("production", ""), ("efficiency", "pr-eff"),
                 ("breakout", "pr-brk"))


def _rk_esc(s) -> str:
    """rkEsc parity: escape & < > and double quotes."""
    return (str("" if s is None else s)
            .replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _rk_pct(row: dict, key: str):
    p = (row.get("percentiles") or {}).get(key)
    if p is None or p == "":
        return None
    try:
        return float(p)
    except (TypeError, ValueError):
        return None


def _rk_stat_cell(row: dict, key: str, extra_cls: str) -> str:
    p = _rk_pct(row, key)
    if p is None:
        return f'<span class="rk-pct rk-pct-dash {extra_cls}">&ndash;</span>'
    txt = str(int(p)) if p.is_integer() else str(p)
    return f'<span class="rk-pct {extra_cls}">{txt}</span>'


def _rk_grade_cell(row: dict) -> str:
    s = row.get("prospect_score")
    try:
        f = float(s) if s not in (None, "") else float("nan")
    except (TypeError, ValueError):
        f = float("nan")
    if f != f:  # NaN: muted dash, never a placeholder number
        return '<span class="pr-grade none">-</span>'
    return f'<span class="pr-grade">{f:.1f}</span>'


def _rk_board_row_html(r: dict) -> str:
    """One board row, mirroring the client's rkBoardRow markup.

    The watchlist star is the only client-only piece (it reads
    localStorage); the client render adds it back on load.
    """
    pid = r.get("player_id") or ""
    pos = str(r.get("position") or "").upper()
    rank_txt = "-"
    rank = r.get("overall_rank")
    if rank not in (None, ""):
        try:
            rank_txt = str(int(float(rank)))
        except (TypeError, ValueError):
            pass
    delta = ""
    d = r.get("rank_delta")
    if d not in (None, ""):
        try:
            di = int(float(d))
        except (TypeError, ValueError):
            di = 0
        if di != 0:
            delta = (
                f'<span class="pr-rank-delta {"up" if di > 0 else "down"}" '
                f'title="{abs(di)} spot{"s" if abs(di) != 1 else ""} overall">'
                f'{"&#9650;" if di > 0 else "&#9660;"}{abs(di)}</span>'
            )
    pos_rank = f"{pos}{r.get('position_rank')}" if pos and r.get("position_rank") else ""
    school = r.get("school") or ""
    if pos_rank and school:
        meta = f"{_rk_esc(pos_rank)} &middot; {_rk_esc(school)}"
    elif pos_rank:
        meta = _rk_esc(pos_rank)
    elif school:
        meta = _rk_esc(school)
    else:
        meta = ""
    badge = (f'<span class="pos-badge {_rk_esc(pos)}">{_rk_esc(pos)}</span>'
             if pos else "")
    meta_html = f'<span class="rk-meta">{meta}</span>' if meta else ""
    cells = "".join(_rk_stat_cell(r, key, cls) for key, cls in _RK_PCT_CELLS)
    return (
        f'<div class="pr-player-row pr-grid-row" data-pid="{_rk_esc(pid)}" '
        f'role="button" tabindex="0" aria-label="{_rk_esc(r.get("name") or "")}">'
        f'<span class="pr-rank">#{rank_txt}{delta}</span>'
        f'<span class="rk-player"><span class="pr-name">'
        f'<span class="pr-nm">{_rk_esc(r.get("name") or "Unknown")}</span>'
        f'{badge}</span>{meta_html}</span>'
        f'{cells}{_rk_grade_cell(r)}</div>'
    )


def _rk_band_divider_html(band: str) -> str:
    color = _RK_BAND_COLORS.get(band, "#94a3b8")
    label = _RK_BAND_SHORT.get(band, "")
    return (
        f'<div class="pr-tier-divider">'
        f'<div class="pr-tier-divider-line" style="background:{color}"></div>'
        f'<span class="pr-tier-divider-label" style="color:{color}">'
        f'{_rk_esc(label)}</span>'
        f'<div class="pr-tier-divider-line" style="background:{color}"></div>'
        f'</div>'
    )


def _prospects_ssr():
    """(rows_html, shown, featured_total, total) for the initial
    server render.

    The board's default view is the featured pool (rookie_api's
    _attach_featured flags ride the rows), so the static rows are
    the featured top rows in default board order: overall rank
    ascending, unranked last, band dividers where the band changes.
    An unflagged row counts as featured, matching the client, so a
    flagless payload renders the full board exactly as before.
    ("", 0, 0, 0) when no board can be built (no data yet, DB down).
    """
    now = _time.time()
    cached = _ssr_cache.get("v")
    if cached and now - cached[4] < _SSR_TTL_SECONDS:
        return cached[0], cached[1], cached[2], cached[3]
    rows_html, shown, featured_total, total = "", 0, 0, 0
    try:
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class
        from dashboard_services.rookie_api import get_board_rows

        rows = get_board_rows(get_active_rookie_class())
        total = len(rows)
        visible = [r for r in rows if r.get("featured") is not False]
        featured_total = len(visible)

        def _rank_key(r):
            v = r.get("overall_rank")
            if v in (None, ""):
                return (1, 0.0)
            try:
                return (0, float(v))
            except (TypeError, ValueError):
                return (1, 0.0)

        parts, last_band = [], None
        for r in sorted(visible, key=_rank_key)[:_SSR_LIMIT]:
            band = (r.get("tag") or {}).get("band")
            if band and band != last_band:
                parts.append(_rk_band_divider_html(band))
                last_band = band
            parts.append(_rk_board_row_html(r))
        rows_html = "".join(parts)
        shown = min(featured_total, _SSR_LIMIT)
    except Exception:
        rows_html, shown, featured_total, total = "", 0, 0, 0
    if rows_html:
        _ssr_cache["v"] = (rows_html, shown, featured_total, total, now)
    return rows_html, shown, featured_total, total


def _inject_ssr_rows(body: str) -> str:
    """Swap the shell's empty board for the server-rendered top rows.

    With rows present, the column header and count line render visible
    (the states the client sets after load) and the loading skeleton is
    hidden; the client still replaces #rkList with the full board when
    its fetch lands. Without rows the body is returned untouched.
    """
    rows_html, shown, featured_total, total = _prospects_ssr()
    if not rows_html:
        return body
    if featured_total < total:
        count_line = (f"Showing {shown} of {featured_total} featured "
                      f"prospects · {total} total")
    else:
        count_line = f"Showing {shown} of {total} prospects"
    body = body.replace(
        '<div id="rkTableHeader" class="pr-grid-row" style="display:none">',
        '<div id="rkTableHeader" class="pr-grid-row">', 1)
    body = body.replace(
        '<div id="rkCount" style="display:none;"></div>',
        f'<div id="rkCount">{count_line}</div>', 1)
    body = body.replace(
        '<div id="rkLoading" class="sk-list" style="margin-top:4px;">',
        '<div id="rkLoading" class="sk-list" style="display:none;margin-top:4px;">', 1)
    body = body.replace(
        '<div id="rkList"></div>',
        f'<div id="rkList">{rows_html}</div>', 1)
    return body


def _rk_class_options() -> str:
    """Class selector options: All, then every class from the active
    class down to 2016 (the archive's first class). The active class
    is the default selection; the board's first paint is always the
    active class."""
    try:
        from data_building.rookie_pipeline.pipeline import (
            get_active_rookie_class)
        active = int(get_active_rookie_class())
    except Exception:
        import datetime as _dt
        active = _dt.datetime.now().year
    opts = ['<option value="all">All</option>']
    for y in range(active, 2015, -1):
        sel = ' selected' if y == active else ''
        opts.append(f'<option value="{y}"{sel}>{y}</option>')
    return "".join(opts)


def build_prospects_body(is_admin: bool = False) -> str:
    admin_flag = "true" if is_admin else "false"
    body = f"""<script>window.RK_IS_ADMIN = {admin_flag};</script>""" + """
<div class="card central" id="prospectsCard">
  <div class="card-header" style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px;">
    <div>
      <h1 id="rookiesTitle">Rookie Prospects</h1>
      <div style="font-size: 15px; color: var(--text-muted); margin-top: 4px;">
        <span id="rkPoolLine">Dynasty prospect rankings - production, athleticism, and efficiency combined</span>
      </div>
      <div id="rkPausedBanner" style="display:none;margin-top:10px;padding:8px 12px;border-radius:8px;
           border:1px solid color-mix(in srgb,#b45309 35%,var(--border));background:color-mix(in srgb,#b45309 12%,transparent);
           font-size:13px;color:var(--text);">
        Prospect rankings are paused until the next draft cycle. Showing the last published board
        <span id="rkPausedAsOf"></span>.
      </div>
    </div>
    <button type="button" class="btn btn-ghost btn-sm" onclick="rkExportCSV()" title="Export CSV" aria-label="Export CSV"><img src="/static/images/download-solid.png" alt="" style="width:14px;height:14px;vertical-align:-2px;opacity:.75;"> Export</button>
  </div>

  <!-- Rankings panel -->
  <div id="rk-panel-rankings" class="card-body" style="padding-top:0;">

    <!-- Controls -->
    <div class="filter-controls-container">
      <!-- Row 1: Search + pills -->
      <div class="filter-row filter-row-primary">
        <div class="filter-search">
          <input id="rookieSearch" type="text" placeholder="Search prospects…" autocomplete="off">
          <span class="mag"><i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i></span>
          <button id="rookieSearchClear" onclick="rkClearSearch()" aria-label="Clear search"
            style="display:none;position:absolute;right:8px;top:50%;transform:translateY(-50%);
                   background:none;border:none;cursor:pointer;color:var(--text-muted);
                   font-size:15px;padding:2px;">&#x2715;</button>
        </div>
        <div class="otc-day-filters filter-positions">
          <button class="otc-day-filter pos-pill active" data-pos="ALL" onclick="rkTogglePos('ALL')">All</button>
          <button class="otc-day-filter pos-pill" data-pos="QB"  onclick="rkTogglePos('QB')">QB</button>
          <button class="otc-day-filter pos-pill" data-pos="RB"  onclick="rkTogglePos('RB')">RB</button>
          <button class="otc-day-filter pos-pill" data-pos="WR"  onclick="rkTogglePos('WR')">WR</button>
          <button class="otc-day-filter pos-pill" data-pos="TE"  onclick="rkTogglePos('TE')">TE</button>
        </div>
      </div>

      <!-- Row 2: View + class + sort -->
      <div class="filter-row filter-row-secondary">
        <div class="otc-day-filters filter-views">
          <button class="otc-day-filter view-pill active" data-view="featured" onclick="rkSetView('featured')">Featured</button>
          <button class="otc-day-filter view-pill" data-view="all" onclick="rkSetView('all')">All prospects</button>
        </div>
        <div class="filter-sort-group">
          <div class="filter-sort">
            <label class="filter-label" for="rkClass">Class</label>
            <select id="rkClass" onchange="rkSetClass(this.value)"><!--RK_CLASS_OPTIONS--></select>
          </div>
          <div class="filter-sort">
            <label class="filter-label" for="rkSort">Sort</label>
            <select id="rkSort" onchange="rkSetSortKey(this.value)">
              <option value="rank">Rank</option>
              <option value="prod">Production %</option>
              <option value="eff">Efficiency %</option>
              <option value="brk">Breakout %</option>
              <option value="name">Name</option>
            </select>
          </div>
        </div>
      </div>
    </div>

    <!-- Past-class note: archive views only (shown by rkApplyBoard) -->
    <div id="rkArchiveNote" style="display:none;font-size:12px;color:var(--text-muted);margin:0 0 10px;">
      Past classes graded with the current model. Not the board as it stood on draft day.
    </div>

    <!-- Count -->
    <div id="rkCount" style="display:none;"></div>

    <!-- Column header (native board grammar; shown by rkRender) -->
    <div id="rkTableHeader" class="pr-grid-row" style="display:none">
      <span>#</span>
      <span data-pr-sort-col="player">Player</span>
      <span class="th-r" data-pr-sort-col="prod">Prod</span>
      <span class="th-r" id="rkEffHeader" data-pr-sort-col="eff">Eff</span>
      <span class="th-r" id="rkBrkHeader" data-pr-sort-col="brk">Brk</span>
      <span class="th-r">Grade</span>
    </div>

    <!-- Loading: flat skeleton rows in the board's own grid, so the
         swap to real rows keeps the geometry. Shown only while a fetch
         is in flight, and never together with rendered rows (the JS
         clears the board in the same pass that shows it). -->
    <div id="rkLoading" class="sk-list" style="margin-top:4px;">
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:44%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:29%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:37%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:25%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:51%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:33%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:41%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:24%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:47%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:30%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:39%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:27%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
    </div>

    <!-- Load error: shown only when a fetch failed and no board is
         painted (with SSR rows on screen the failure stays silent). -->
    <div id="rkError" style="display:none;color:var(--text-muted);margin-top:4px;">Failed to load rookie data. Please refresh.</div>

    <!-- Rows -->
    <div id="rkList"></div>

    <!-- Empty -->
    <div id="rkEmpty" style="display:none;">
      <div class="empty-state">
        <span class="empty-state-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m20 20-4.7-4.7"/></svg></span>
        <p class="empty-state-title">No prospects match</p>
        <p class="empty-state-msg">Try clearing a filter or widening your position and tier selections.</p>
      </div>
    </div>

  </div><!-- end rk-panel-rankings -->

</div>

<!-- Prospect detail modal -->
<div id="rkModal" style="display:none;position:fixed;inset:0;z-index:10500;
     display:none;align-items:center;justify-content:center;padding:20px;
     background:rgba(15,23,42,0.7);backdrop-filter:blur(4px);">
  <div id="rkModalContent"
    style="background:var(--card);border-radius:16px;max-width:1080px;width:100%;
           max-height:90vh;overflow-y:auto;overflow-x:hidden;position:relative;
           box-shadow:0 24px 48px rgba(15,23,42,0.25);">
    <!-- filled by JS -->
  </div>
</div>
""" + """
<style>
  /* ===== Card: native board geometry (players-board grammar) ===== */
  #prospectsCard { max-width: 1180px; overflow: visible; }
  /* Real h1 (was h2) with the exact specified values the h2 rendered with,
     so the swap changes semantics only, not the layout. */
  #rookiesTitle { font-size: 18px; font-weight: 700; margin: 0; text-align: left; }
  /* The global h1::after is a 300px centered sky bar meant for standalone
     hero titles; inside this card header it renders as a stray floating
     bar between the title and the subtitle. Suppress it (same opt-out as
     .wl-page-title / .compare-page-title in dashboard.css). */
  #rookiesTitle::after { display: none; }
  /* Export is the only .btn on this page and dashboard.css defines no
     .btn/.btn-ghost/.btn-sm at all, so it fell back to the UA button
     padding (1px 6px, 22px tall) in the global accent fill. Give it real
     ghost-button geometry, scoped to this card. */
  #prospectsCard .btn-ghost { display: inline-flex; align-items: center; gap: 6px; padding: 7px 12px; min-height: 32px; background: transparent; border: 1px solid var(--border); border-radius: 8px; color: var(--text-muted); font-size: 13px; font-weight: 600; line-height: 1; white-space: nowrap; }
  #prospectsCard .btn-ghost:hover { color: var(--text); border-color: var(--accent); }

  /* ===== Filter controls: players-board two-row bar ===== */
  .filter-controls-container { display: flex; flex-direction: column; gap: 10px; padding: 14px 0 12px; border-bottom: 1px solid var(--border); margin-bottom: 10px; }
  .filter-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; justify-content: space-between; }
  .filter-row-primary { gap: 12px; }
  .filter-row-secondary { padding-top: 2px; flex-wrap: nowrap; align-items: center; justify-content: flex-end; }
  .filter-views { margin-right: auto; }
  .filter-search { position: relative; flex: 1; min-width: 200px; }
  .filter-search input { width: 100%; height: 36px; padding: 8px 32px 8px 34px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-bg); color: var(--text); font-size: 13px; outline: none; box-sizing: border-box; font-family: inherit; }
  .filter-search .mag { position: absolute; left: 10px; top: 50%; transform: translateY(-50%); color: var(--text-muted); font-size: 13px; pointer-events: none; }
  .filter-positions { display: flex; gap: 6px; flex-wrap: wrap; }
  .filter-sort-group { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
  .filter-sort { display: flex; align-items: center; gap: 8px; }
  .filter-label { font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: .04em; }
  .filter-sort select { padding: 7px 30px 7px 11px; border-radius: 9px; border: 1px solid var(--border); background: var(--card-bg); color: var(--text); font-size: 13px; font-weight: 600; cursor: pointer; outline: none; min-height: 36px; min-width: 128px; font-family: inherit; -webkit-appearance: none; appearance: none; background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E"); background-repeat: no-repeat; background-position: right 11px center; }
  .filter-sort select:hover { border-color: var(--accent); }

  /* ===== Board: pr-grid rows ===== */
  #rkCount { font-size: 13px; color: var(--text-muted); margin: 0 0 10px; }
  .pr-grid-row { display: grid; grid-template-columns: 76px minmax(0,1fr) 64px 64px 64px 72px; align-items: center; column-gap: 0; }
  .pr-grade { text-align: right; font-size: 14px; font-weight: 700; line-height: 1.2; color: var(--accent); font-variant-numeric: tabular-nums; white-space: nowrap; }
  .pr-grade.none { color: var(--text-subtle); font-weight: 600; }
  #rkTableHeader { display: grid; padding: 6px 12px; border-radius: 6px; background: var(--accent-soft); font-size: 11px; font-weight: 700; color: var(--accent); letter-spacing: .04em; text-transform: uppercase; position: sticky; top: 60px; z-index: 20; box-shadow: 0 -8px 0 0 var(--card), 0 10px 14px -12px rgba(0,0,0,.4); margin-bottom: 2px; }
  #rkTableHeader [data-pr-sort-col] { cursor: pointer; user-select: none; }
  #rkTableHeader [data-pr-sort-col]:hover { color: var(--text); }
  #rkTableHeader .th-r { text-align: right; }
  .pr-player-row { padding: 8px 12px; cursor: pointer; transition: background .12s ease; }
  .pr-player-row:hover { background: var(--accent-soft); }
  .pr-player-row + .pr-player-row { border-top: 1px solid var(--border); }
  .pr-player-row:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
  /* Loading skeleton: flat rows in the board's own grid (the generic
     .sk-list card spacing is neutralized), hairline-separated like
     real rows, with the eff/brk cells carrying the real cells' classes
     so the responsive column drops apply in lockstep. */
  #rkLoading { gap: 0; }
  .rk-sk-row { padding: 8px 12px; }
  .rk-sk-row + .rk-sk-row { border-top: 1px solid var(--border); }
  .rk-sk-bar { display: inline-block; height: 12px; border-radius: 4px; vertical-align: middle; }
  .rk-sk-name { display: block; height: 15px; }
  .rk-sk-meta { display: block; height: 10px; margin-top: 6px; }
  .pr-rank { font-size: 13px; font-weight: 700; color: var(--text-muted); display: flex; align-items: center; gap: 6px; justify-content: flex-start; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .pr-rank-delta { font-size: 11px; font-weight: 800; line-height: 1; white-space: nowrap; }
  .pr-rank-delta.up { color: var(--win); }
  .pr-rank-delta.down { color: var(--loss); }
  .pr-name { font-size: 13px; font-weight: 600; color: var(--text); display: flex; align-items: center; gap: 5px; flex-wrap: nowrap; min-width: 0; }
  .pr-nm { min-width: 0; line-height: 1.3; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  /* Player-name hover contract (site-wide): names dim, never underline. */
  .pr-nm:hover { opacity: 0.72; }
  .pr-wl-star { color: var(--gold); font-size: 12px; line-height: 1; margin-left: 5px; }
  .rk-player { display: block; min-width: 0; }
  .rk-meta { display: block; font-size: 11px; color: var(--text-muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  /* Percentile cells: plain numbers only (clean-numbers board), right
     aligned and vertically centered in the row. */
  .rk-pct { display: flex; align-items: center; justify-content: flex-end; font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--text); }
  .rk-pct-dash { color: var(--text-muted); font-weight: 400; }
  .pr-tier-divider { display: flex; align-items: center; gap: 8px; padding: 5px 0 3px; pointer-events: none; }
  .pr-tier-divider-line { flex: 1; height: 1px; opacity: .5; }
  .pr-tier-divider-label { font-size: 11px; font-weight: 700; letter-spacing: .06em; opacity: .75; white-space: nowrap; text-transform: uppercase; }

  /* Position chip: the site-wide .pos-badge from dashboard.css (the
     matchups page chip), at the matchup board's compact render size. */
  .pr-player-row .pos-badge { width: 34px; height: 20px; font-size: 11px; padding: 1px 4px; display: inline-flex; align-items: center; justify-content: center; flex: none; }
  /* In-season chip: quieter wash than the position chip */
  .m-early { display: inline-block; padding: 2px 6px; border-radius: 5px; font-size: 10px; font-weight: 600; background: color-mix(in srgb, var(--text-muted) 10%, transparent); color: var(--text-muted); white-space: nowrap; }
  .state-chip { display: inline-block; padding: 3px 7px; border-radius: 5px; font-size: 10px; font-weight: 600; background: color-mix(in srgb, var(--text-muted) 10%, transparent); color: var(--text-muted); white-space: nowrap; }

  @media (max-width: 1100px) {
    #prospectsCard .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 60px 60px 60px 68px; column-gap: 0; }
  }
  @media (max-width: 768px) {
    /* GUI audit Fix 3: 11px floor for board chip labels on mobile
       (the In-Season chip was 10px at this width; the position badge
       is 11px at every width via the board row rule). */
    .m-early { font-size: 11px; }
    .filter-row-primary { flex-direction: column; align-items: stretch; }
    .filter-search { max-width: 100%; }
    /* One consistent 44px control height across the whole bar on
       phones (the coarse-pointer floors already push the selects and
       CSD triggers there; the search field was the odd one out). */
    .filter-search input { height: 44px; }
    .filter-positions { justify-content: flex-start; gap: 6px; }
    .filter-row-secondary { flex-wrap: wrap; gap: 8px; }
    .filter-sort-group { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0,1fr); gap: 10px; width: 100%; }
    /* Label inline with its select, not stacked above it: the stacked
       form-field look cost ~23px per column and made the two selects
       read as unrelated inputs instead of one sort row. */
    .filter-sort { min-width: 0; flex-direction: row; align-items: center; gap: 6px; }
    .filter-sort select { flex: 1; width: auto; min-width: 0; }
    #prospectsCard .filter-sort .csd-wrap { flex: 1; min-width: 0; }
    /* board: the breakout column yields first, like Age on the players board
       (scoped to #prospectsCard: dashboard.css carries global players-board
       .pr-grid-row phone rules that must not leak into this board) */
    #prospectsCard .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 54px 54px 46px !important; column-gap: 0; }
    .pr-brk, #rkBrkHeader { display: none !important; }
  }
  @media (max-width: 600px) {
    /* Header: Export stays on the title row (top right) instead of
       wrapping onto its own row under the subtitle. */
    #prospectsCard .card-header { flex-wrap: nowrap !important; }
    #prospectsCard .card-header .btn-ghost { flex: none; margin-top: 2px; }
    .filter-controls-container { gap: 8px; padding: 10px 0; }
    .filter-row-primary { flex-direction: column; align-items: stretch; gap: 8px; }
    .filter-search { min-width: 0; }
    /* Position pills as one even segmented row: at their natural
       width the short labels (QB/RB/WR/TE) plus the 44px coarse
       floors rendered as five near-square tiles stranded on the
       left of the row. Equal flex widths fill the row and read as
       a single control. */
    .filter-positions { flex-wrap: nowrap; width: 100%; min-width: 0; align-items: center; }
    .filter-positions .pos-pill { flex: 1 1 0; min-width: 0; padding-left: 4px; padding-right: 4px; }
    #prospectsCard .pr-grid-row { grid-template-columns: 64px minmax(0,1fr) 50px 50px 56px !important; column-gap: 0; }
    .m-early { display: none; }
  }
  @media (max-width: 480px) {
    /* phone: rank | player | production | grade, like rank | name | ppg | value on players */
    #prospectsCard .pr-grid-row { grid-template-columns: 66px minmax(0,1fr) 54px 60px !important; column-gap: 0; }
    .pr-eff, #rkEffHeader { display: none !important; }
    .pr-wl-star { font-size: 11px; margin-left: 4px; }
  }

  /* Prospect report-card modal styles (and the .tag-chip family
     the comparables render with) live in static/dashboard.css,
     shared with the app.js fallback modal. */
</style>
""" + """
<script>
  var rkAllPlayers = [];   // full unfiltered list - never replaced after load
  var rkPercentilePool = '';  // percentile basis line from the rankings payload
  var rkPosFilters = new Set();
  var rkFeaturedOnly = true;  // board view: featured pool by default, every load
  var rkSearch    = '';
  var rkLoaded    = false;
  var rkPipelinePaused = false;
  var rkDraftYear = null;
  var rkDraftComplete = false;
  var rkViewSel = '';      // class on show: 'all' or a year string (set on load)
  var rkIsArchiveView = false;  // payload came from the past-class archive
  var rkShowYearMeta = false;   // append the class year to row meta lines
  var rkSortKey = 'rank';  // active sort key (mirrors the #rkSort dropdown)
  var rkSortDir = 'asc';   // 'asc' | 'desc' -- flipped by clicking a column header
  // Default direction when a sort key is first chosen.
  var RK_SORT_DIRS = { rank: 'asc', prod: 'desc', eff: 'desc', brk: 'desc', name: 'asc' };

  // Watchlist (localStorage-backed) with the shared undo toast.
  var rkWatch = {};
  try {
    JSON.parse(localStorage.getItem('rkWatchlistV1') || '[]').forEach(function(id){ rkWatch[id] = true; });
  } catch (e) {}
  function rkSaveWatch() {
    try { localStorage.setItem('rkWatchlistV1', JSON.stringify(Object.keys(rkWatch))); } catch (e) {}
  }

  function rkEsc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function rkInitials(name) {
    var parts = String(name || '').split(' ');
    return (((parts[0] || '').charAt(0) + (parts[1] ? parts[1].charAt(0) : '')) || '?').toUpperCase();
  }
  // ── Percentile display ─────────────────────────────────────────────────
  // Percentile values come from the API (computed within position against
  // the graded reference population); a null percentile renders nothing,
  // never a placeholder. The numeric prospect grade renders beside them
  // (board Grade column, modal Prospect Grade card).
  var RK_PCT_BOARD = [
    { key: 'production', label: 'Production', color: '#38bdf8' },
    { key: 'efficiency', label: 'Efficiency', color: '#38bdf8' },
    { key: 'breakout', label: 'Breakout', color: '#38bdf8' }
  ];
  var RK_TAG_CLASS = { elite: 'tag-elite', great: 'tag-great', good: 'tag-good', average: 'tag-average', day3: 'tag-day3' };
  var RK_BAND_COLORS = { elite: 'var(--accent)', great: '#0ea5e9', good: '#122d4b', average: '#64748b', day3: '#64748b' };
  var RK_BAND_SHORT = { elite: 'Elite', great: 'Great', good: 'Good', average: 'Average', day3: 'Day 3' };
  function rkTagChip(tag, mini) {
    if (!tag || !tag.label) return '';
    return '<span class="tag-chip' + (mini ? ' tag-mini' : '') + ' ' +
      (RK_TAG_CLASS[tag.band] || '') + '">' + rkEsc(tag.label) + '</span>';
  }
  function rkPosRankLabel(r) {
    return (r.position && r.position_rank) ? String(r.position).toUpperCase() + r.position_rank : '';
  }
  function rkHeightStr(r) {
    var ht = parseInt(r.height_inches, 10);
    if (isNaN(ht)) return '';
    return Math.floor(ht / 12) + "'" + (ht % 12) + '"';
  }
  function rkWeightStr(r) {
    return r.weight_lbs ? r.weight_lbs + ' lbs' : '';
  }
  function rkPctOf(r, key) {
    var p = r && r.percentiles ? r.percentiles[key] : null;
    if (p == null || p === '' || isNaN(+p)) return null;
    return +p;
  }

  // ── Board ──────────────────────────────────────────────────────────────
  // One percentile stat cell: the plain number only, right-aligned and
  // vertically centered in the row (clean-numbers board, per the
  // approved mock). A missing percentile renders a muted dash, never a
  // blank hole.
  function rkStatCell(r, def, extraCls) {
    var p = rkPctOf(r, def.key);
    if (p === null) return '<span class="rk-pct rk-pct-dash ' + extraCls + '">&ndash;</span>';
    return '<span class="rk-pct ' + extraCls + '">' + p + '</span>';
  }

  // The numeric prospect grade cell (one decimal, right edge of the row).
  // A missing score renders the muted dash, never a placeholder number.
  function rkGradeCell(r) {
    var s = r.prospect_score == null || r.prospect_score === ''
      ? NaN : parseFloat(r.prospect_score);
    if (isNaN(s)) return '<span class="pr-grade none">-</span>';
    return '<span class="pr-grade">' + s.toFixed(1) + '</span>';
  }

  // One board row (native pr-grid grammar): rank + movement triangles,
  // name with the site-wide position badge (the matchups page chip)
  // over a "WR1 · Ohio State" meta line, percentile stats as plain
  // numbers, numeric grade. No band chip and no In-Season chip on the
  // row: the tier divider lines carry the band, and the season state
  // shows once in the filter tags.
  function rkBoardRow(r) {
    var pid = r.player_id || '';
    var pos = (r.position || '').toUpperCase();
    var rank = r.overall_rank != null && r.overall_rank !== '' ? +r.overall_rank : null;
    var delta = '';
    var d = r.rank_delta == null || r.rank_delta === '' ? null : parseInt(r.rank_delta, 10);
    if (d !== null && !isNaN(d) && d !== 0) {
      delta = '<span class="pr-rank-delta ' + (d > 0 ? 'up' : 'down') + '" title="' +
        Math.abs(d) + ' spot' + (Math.abs(d) === 1 ? '' : 's') + ' overall">' +
        (d > 0 ? '&#9650;' : '&#9660;') + Math.abs(d) + '</span>';
    }
    var star = rkWatch[pid]
      ? '<span class="pr-wl-star" title="On your watchlist">&#9733;</span>' : '';
    var posRank = rkPosRankLabel(r);
    var metaTxt = '';
    if (posRank && r.school) metaTxt = rkEsc(posRank) + ' &middot; ' + rkEsc(r.school);
    else if (posRank) metaTxt = rkEsc(posRank);
    else if (r.school) metaTxt = rkEsc(r.school);
    // Archive and combined views tag each row with its class year:
    // the same player name can appear in more than one class era.
    if (rkShowYearMeta && r.draft_class_year) {
      metaTxt = metaTxt ? metaTxt + ' &middot; ' + rkEsc(r.draft_class_year)
                        : rkEsc(r.draft_class_year);
    }
    return '<div class="pr-player-row pr-grid-row" data-pid="' + rkEsc(pid) + '" role="button" tabindex="0" aria-label="' + rkEsc(r.name || '') + '">' +
      '<span class="pr-rank">#' + (rank !== null && !isNaN(rank) ? rank : '-') + delta + '</span>' +
      '<span class="rk-player"><span class="pr-name"><span class="pr-nm">' + rkEsc(r.name || 'Unknown') + star + '</span>' +
        (pos ? '<span class="pos-badge ' + rkEsc(pos) + '">' + rkEsc(pos) + '</span>' : '') +
        '</span>' +
        (metaTxt ? '<span class="rk-meta">' + metaTxt + '</span>' : '') +
      '</span>' +
      rkStatCell(r, RK_PCT_BOARD[0], '') +
      rkStatCell(r, RK_PCT_BOARD[1], 'pr-eff') +
      rkStatCell(r, RK_PCT_BOARD[2], 'pr-brk') +
      rkGradeCell(r) +
    '</div>';
  }

  // Tier line at the head of each band group on the default board order
  // (short band name in the band hue). Printed above the first group
  // too: with no tag chips on the rows, the tier lines are what name
  // every band.
  function rkBandDivider(band) {
    var color = RK_BAND_COLORS[band] || '#94a3b8';
    var label = RK_BAND_SHORT[band] || '';
    return '<div class="pr-tier-divider"><div class="pr-tier-divider-line" style="background:' +
      color + '"></div><span class="pr-tier-divider-label" style="color:' + color + '">' +
      rkEsc(label) + '</span><div class="pr-tier-divider-line" style="background:' +
      color + '"></div></div>';
  }

  // Filtered + sorted view of the board (shared by render and CSV export).
  function rkVisiblePlayers() {
    var players = rkAllPlayers.slice();
    // Featured view: a row the server did not flag featured stays out
    // (an unflagged row counts as featured, so flagless payloads, the
    // archive included, render exactly as before).
    if (rkFeaturedOnly) {
      players = players.filter(function(r) { return r.featured !== false; });
    }
    if (rkPosFilters.size > 0) {
      players = players.filter(function(r) {
        return rkPosFilters.has((r.position || '').toUpperCase());
      });
    }
    if (rkSearch.length > 0) {
      var q = rkSearch;
      // Shared matcher (brNameMatch, core bundle): normalized / compact /
      // initials / typo tolerant, ranked score -> prospect_score.
      if (typeof brRankPlayersByName === 'function') {
        return brRankPlayersByName(players, q, function(r) {
          return parseFloat(r.prospect_score || 0);
        });
      }
      var qL = q.toLowerCase();
      return players
        .map(function(r) {
          var n = (r.name || '').toLowerCase();
          return { r: r, s: n.includes(qL) ? 100 + (100 - n.indexOf(qL)) : 0 };
        })
        .filter(function(x) { return x.s > 0; })
        .sort(function(a, b) {
          return b.s - a.s ||
            (parseFloat(b.r.prospect_score || 0) - parseFloat(a.r.prospect_score || 0));
        })
        .map(function(x) { return x.r; });
    }
    var sortBy = rkSortKey;
    var rkDirMult = rkSortDir === 'asc' ? 1 : -1;
    players.sort(function(a, b) {
      if (sortBy === 'prod' || sortBy === 'eff' || sortBy === 'brk') {
        var ck = sortBy === 'prod' ? 'production' : (sortBy === 'eff' ? 'efficiency' : 'breakout');
        var av = rkPctOf(a, ck), bv = rkPctOf(b, ck);
        if (av === null && bv === null) return 0;
        if (av === null) return 1;   // missing percentiles always last
        if (bv === null) return -1;
        return (av - bv) * rkDirMult;
      }
      if (sortBy === 'name') {
        return String(a.name || '').localeCompare(String(b.name || '')) * rkDirMult;
      }
      var ar = a.overall_rank > 0 ? +a.overall_rank : null;
      var br = b.overall_rank > 0 ? +b.overall_rank : null;
      if (ar === null && br === null) return 0;
      if (ar === null) return 1;
      if (br === null) return -1;
      return (ar - br) * rkDirMult;
    });
    return players;
  }

  // The count line reflects the active view: in the featured view it
  // names the featured pool and the full class behind it; in the All
  // view (or when the whole class is featured) it is the plain line.
  function rkCountLine(shown) {
    var total = rkAllPlayers.length;
    if (rkFeaturedOnly) {
      var feat = 0;
      rkAllPlayers.forEach(function(r) { if (r.featured !== false) feat++; });
      if (feat < total) {
        return 'Showing ' + shown + ' of ' + feat +
          ' featured prospects · ' + total + ' total';
      }
    }
    return 'Showing ' + shown + ' of ' + total + ' prospects';
  }

  function rkRender() {
    if (!rkLoaded) return;
    var listEl = document.getElementById('rkList');
    var emptyEl = document.getElementById('rkEmpty');
    var countEl = document.getElementById('rkCount');
    var headEl = document.getElementById('rkTableHeader');
    if (!listEl) return;
    var list = rkVisiblePlayers();

    if (!list.length) {
      listEl.innerHTML = '';
      if (emptyEl) {
        emptyEl.style.display = 'block';
        var emptyTitle = emptyEl.querySelector('.empty-state-title');
        var emptyMsg = emptyEl.querySelector('.empty-state-msg');
        var pausedEmpty = rkPipelinePaused && rkAllPlayers.length === 0 &&
          rkPosFilters.size === 0 && !rkSearch;
        if (emptyTitle) {
          emptyTitle.textContent = pausedEmpty ? 'Prospect rankings paused' : 'No prospects match';
        }
        if (emptyMsg) {
          emptyMsg.textContent = pausedEmpty
            ? 'The rookie pipeline is paused until the next draft cycle. Rankings will return when the class is rebuilt.'
            : 'Try clearing a filter or widening your position and tier selections.';
        }
      }
      if (headEl) headEl.style.display = 'none';
      if (countEl) countEl.style.display = 'none';
      return;
    }

    if (emptyEl) emptyEl.style.display = 'none';
    if (headEl) headEl.style.display = '';
    if (countEl) {
      countEl.textContent = rkCountLine(list.length);
      countEl.style.display = '';
    }

    // Band dividers only make sense on the default board order: all
    // positions, no search, sorted by overall rank ascending.
    var showDividers = rkPosFilters.size === 0 && !rkSearch &&
                       rkSortKey === 'rank' && rkSortDir === 'asc';
    var byPid = {};
    list.forEach(function(r) { byPid[r.player_id || ''] = r; });
    var html = '', lastBand = null;
    list.forEach(function(r) {
      var band = r.tag ? r.tag.band : null;
      if (showDividers && band && band !== lastBand) {
        html += rkBandDivider(band);
        lastBand = band;
      }
      html += rkBoardRow(r);
    });
    listEl.innerHTML = html;
    listEl.querySelectorAll('.pr-player-row').forEach(function(rowEl) {
      var r = byPid[rowEl.getAttribute('data-pid')];
      if (!r) return;
      rowEl.addEventListener('click', function() { rkOpenModal(r); });
      rowEl.addEventListener('keydown', function(ev) {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          rkOpenModal(r);
        }
      });
    });
  }

  // Export the current (filtered, sorted) board as CSV.
  function rkExportCSV() {
    var rows = [['Rank', 'Player', 'Position', 'School', 'Pos Rank',
                 'Production Pct', 'Efficiency Pct', 'Breakout Pct',
                 'Grade']];
    rkVisiblePlayers().forEach(function(r) {
      var gs = r.prospect_score == null || r.prospect_score === ''
        ? NaN : parseFloat(r.prospect_score);
      rows.push([
        r.overall_rank != null ? r.overall_rank : '',
        r.name || '', (r.position || '').toUpperCase(), r.school || '',
        rkPosRankLabel(r),
        rkPctOf(r, 'production') !== null ? rkPctOf(r, 'production') : '',
        rkPctOf(r, 'efficiency') !== null ? rkPctOf(r, 'efficiency') : '',
        rkPctOf(r, 'breakout') !== null ? rkPctOf(r, 'breakout') : '',
        isNaN(gs) ? '' : gs.toFixed(1)
      ]);
    });
    var csv = rows.map(function(row) {
      return row.map(function(c) {
        var s = String(c == null ? '' : c);
        return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }).join(',');
    }).join('\\n');
    var blob = new Blob([csv], { type: 'text/csv' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'rookie-prospects-' + (rkViewSel || rkDraftYear || 'class') + '.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function() { URL.revokeObjectURL(a.href); }, 1000);
  }

  function rkSetSortKey(key) {
    rkSortKey = key;
    rkSortDir = RK_SORT_DIRS[key] || 'desc';
    rkRender();
  }
  // Clickable column headers: clicking the active key flips direction,
  // clicking a new key takes its default direction. The dropdown is kept
  // in sync so both controls always agree.
  function rkHeaderSort(key) {
    if (rkSortKey === key) rkSortDir = (rkSortDir === 'desc' ? 'asc' : 'desc');
    else { rkSortKey = key; rkSortDir = RK_SORT_DIRS[key] || 'desc'; }
    var sel = document.getElementById('rkSort');
    if (sel) sel.value = rkSortKey;
    rkRender();
  }

  // Sync the open modal's star + nudge row after a watchlist change.
  function rkSyncModalWatch(card, pid, name) {
    var on = !!rkWatch[pid];
    card.querySelectorAll('.rk-star').forEach(function(s) {
      s.classList.toggle('watching', on);
      if (s.classList.contains('player-modal-watchlist-btn')) {
        s.classList.toggle('player-modal-watchlist-btn--active', on);
        s.setAttribute('aria-pressed', on ? 'true' : 'false');
        s.title = on ? 'Remove from watchlist' : 'Add to watchlist';
      }
    });
    var n = card.querySelector('.m-nudge');
    if (n) {
      n.classList.toggle('on', on);
      var sp = n.querySelector('span');
      if (sp) sp.textContent = on ? 'You will be nudged if ' + name + ' changes tiers.'
                                  : 'Get nudged if ' + name + ' changes tiers.';
    }
  }
  function rkToggleWatchModal(ev, pid, name) {
    ev.stopPropagation();
    if (rkWatch[pid]) {
      delete rkWatch[pid];
      rkSaveWatch();
    } else {
      rkWatch[pid] = true;
      rkSaveWatch();
      if (window.brUndoToast) {
        window.brUndoToast('Watching ' + name + '.', function() {
          delete rkWatch[pid];
          rkSaveWatch();
          rkRender();
          var card = document.getElementById('rkModalContent');
          if (card) rkSyncModalWatch(card, pid, name);
        });
      }
    }
    rkRender();
    var card = document.getElementById('rkModalContent');
    if (card) rkSyncModalWatch(card, pid, name);
  }

  function rkTogglePos(pos) {
    if (pos === 'ALL') {
      rkPosFilters.clear();
    } else {
      if (rkPosFilters.has(pos)) rkPosFilters.delete(pos);
      else rkPosFilters.add(pos);
    }
    document.querySelectorAll('.pos-pill').forEach(function(b) {
      var p = b.getAttribute('data-pos');
      b.classList.toggle('active', p === 'ALL' ? rkPosFilters.size === 0 : rkPosFilters.has(p));
    });
    rkRender();
  }

  // Board view toggle: the featured pool or the full class. A plain
  // filter over the same payload; it composes with the position
  // pills and search, and every page load starts on Featured.
  function rkSetView(view) {
    rkFeaturedOnly = view !== 'all';
    var want = rkFeaturedOnly ? 'featured' : 'all';
    document.querySelectorAll('.view-pill').forEach(function(b) {
      b.classList.toggle('active', b.getAttribute('data-view') === want);
    });
    rkRender();
  }

  function rkClearSearch() {
    document.getElementById('rookieSearch').value = '';
    rkSearch = '';
    document.getElementById('rookieSearchClear').style.display = 'none';
    rkRender();
  }

</script>
""" + """
<script>

  function rkLoadingHtml() {
    return '<div class="rk-detail-loading"><div class="loading-spinner" style="width:12px;height:12px;flex-shrink:0;"></div>Loading\\u2026</div>';
  }

  // ── Prospect report card modal ─────────────────────────────────────
  // Single-scroll report card (approved mock): navy grade header,
  // archetype band, rail (comparables + class standing) beside the
  // main column (production chart, season lines, grouped metric
  // breakdown, numbered scouting notes). Every value renders only
  // when the API returns it; a section with no data is omitted, never
  // filled with a placeholder.
  function rkFmtNum(v) {
    if (v == null || v === '') return '-';
    var n = Number(v);
    if (isNaN(n)) return '-';
    return n >= 1000 ? n.toLocaleString() : String(Math.round(n));
  }

  function rkOrdinal(n) {
    var s = ['th', 'st', 'nd', 'rd'], v = n % 100;
    return n + (s[(v - 20) % 10] || s[v] || s[0]);
  }

  function rkDisplayPercentiles(r, d) {
    if (d && d.percentiles) return d.percentiles;
    return (r && r.percentiles) || {};
  }

  // Name split for the report-card header: everything but the last
  // token is the first name (a generational suffix stays with the
  // last name).
  function rkRcNameParts(name) {
    var parts = String(name || '').trim().split(/\\s+/).filter(Boolean);
    if (!parts.length) return { first: '', last: '' };
    if (parts.length === 1) return { first: '', last: parts[0] };
    var suffixes = { jr: 1, sr: 1, ii: 1, iii: 1, iv: 1, v: 1 };
    var lastIdx = parts.length - 1;
    if (lastIdx > 1 && suffixes[parts[lastIdx].toLowerCase().replace(/\\./g, '')]) lastIdx--;
    return { first: parts.slice(0, lastIdx).join(' '), last: parts.slice(lastIdx).join(' ') };
  }

  function rkRcInitials(name) {
    var p = rkRcNameParts(name);
    var a = (p.first || p.last || '?').charAt(0);
    var b = p.first && p.last ? p.last.charAt(0) : '';
    return (a + b).toUpperCase();
  }

  // Headshot error fallback: a dead CDN URL swaps back to the initials
  // tile the photo replaced, so the hero/mini never shows a broken hole.
  function rkRcImgFallback(img) {
    var mini = img.hasAttribute('data-fb-mini');
    var tile = document.createElement(mini ? 'span' : 'div');
    tile.className = mini ? 'rc-mini-initials' : 'rc-initials';
    tile.innerHTML = mini
      ? rkEsc(rkRcInitials(img.getAttribute('data-fb-name') || ''))
      : '<b>' + rkEsc(rkRcInitials(img.getAttribute('data-fb-name') || '')) + '</b>' +
        (img.getAttribute('data-fb-school')
          ? '<span>' + rkEsc(img.getAttribute('data-fb-school')) + '</span>' : '');
    img.replaceWith(tile);
  }

  function rkRcGradeOf(r, d) {
    var v = (d && d.prospect_score != null && d.prospect_score !== '')
      ? d.prospect_score : r.prospect_score;
    var n = v == null || v === '' ? NaN : parseFloat(v);
    return isNaN(n) ? null : n;
  }

  // Grade number + context line ("WR1 · Elite Prospect") in the
  // header strip; the detail bundle's grade and tag win over the board row's.
  function rkRcFillContext(r, d) {
    var g = document.getElementById('rkRcGrade');
    if (g) {
      var gv = rkRcGradeOf(r, d);
      g.textContent = gv == null ? '-' : gv.toFixed(1);
    }
    var el = document.getElementById('rkRcContext');
    if (!el) return;
    var tag = (d && d.tag) || r.tag || {};
    var lead = rkPosRankLabel(r) ||
      (r.overall_rank != null && r.overall_rank !== '' ? '#' + r.overall_rank : '');
    var parts = [];
    if (lead) parts.push(rkEsc(lead));
    if (tag.label) parts.push('<span class="rc-band-name">' + rkEsc(tag.label) + '</span>');
    el.innerHTML = parts.join('<span class="rc-dot">&middot;</span>');
    // Sticky mini-header mirrors the grade only: no tier title
    // ("Great Prospect" and friends) rides on the sticky bar.
    var mg = document.getElementById('rkRcMiniGrade');
    if (mg) {
      var gv2 = rkRcGradeOf(r, d);
      mg.textContent = gv2 == null ? '-' : gv2.toFixed(1);
    }
  }

  // Header note: the breakout percentile against the drafted pool,
  // from the same percentiles payload the board carries.
  function rkRcFillHeroNote(r, d) {
    var el = document.getElementById('rkRcHeroNote');
    if (!el) return;
    var b = rkDisplayPercentiles(r, d).breakout;
    if (b == null || b === '' || isNaN(+b)) { el.style.display = 'none'; el.innerHTML = ''; return; }
    var pos = (r.position || '').toUpperCase();
    var years = '';
    var m = /(\\d{4})\\s*-\\s*(\\d{4})/.exec(rkPercentilePool || '');
    if (m) years = ', ' + m[1] + '-' + m[2];
    el.innerHTML = '<strong>' + rkOrdinal(Math.round(+b)) +
      ' percentile breakout</strong> vs drafted ' + rkEsc(pos) + 's' + years;
    el.style.display = '';
  }

  // Archetype band: the stored label is "<role> · <style>" (a single
  // role when unpaired); the evidence line splits the stored receipt.
  function rkRcRenderArch(r, d) {
    var host = document.getElementById('rkRcArch');
    if (!host) return;
    var arch = (d && d.archetype) || r.archetype || '';
    if (!arch) {
      host.style.display = 'none'; host.innerHTML = '';
      var staleConf = document.getElementById('rkRcConf');
      if (staleConf) { staleConf.style.display = 'none'; staleConf.innerHTML = ''; }
      return;
    }
    var parts = String(arch).split(' · ');
    var title = parts[0];
    var chip = parts.slice(1).join(' · ');
    var receipt = (d && d.archetype_receipt) || r.archetype_receipt || '';
    var chips = receipt
      ? receipt.split(/[·;]/).map(function(s) { return s.trim(); }).filter(Boolean)
      : [];
    var conf = (d && d.archetype_confidence) || r.archetype_confidence || '';
    var lit = conf === 'High' ? 3 : conf === 'Medium' ? 2 : conf === 'Low' ? 1 : 0;
    var html = '<div class="rc-arch-main">' +
      '<div class="rc-arch-label">Projected Role</div>' +
      '<div class="rc-arch-row"><h3 class="rc-arch-title' + (chip ? '' : ' rc-arch-title-solo') + '">' + rkEsc(title) + '</h3>' +
      (chip ? '<span class="rc-arch-tag">' + rkEsc(chip) + '</span>' : '') + '</div>' +
      '</div>' +
      (chips.length
        ? '<p class="rc-arch-ev" aria-label="Archetype evidence">' + chips.map(function(c) {
            return rkEsc(c).replace(/(\\d[\\d.,]*%?)/, '<b>$1</b>');
          }).join('<span class="rc-ev-sep" aria-hidden="true">·</span>') + '</p>'
        : '');
    host.innerHTML = html;
    host.style.display = '';
    // Data completeness lives in the Grade Breakdown section: a
    // quiet label plus a tiny meter under that section's header.
    // It describes how much college evidence backs the read, not
    // how reliable the grade is.
    var confHost = document.getElementById('rkRcConf');
    if (confHost) {
      if (conf) {
        var segs = '';
        for (var i = 0; i < 3; i++) {
          segs += '<span class="rc-seg' + (i < lit ? ' on' : '') + '"></span>';
        }
        confHost.innerHTML = '<div class="rc-arch-conf-label">Data completeness: ' +
          rkEsc(conf) + '</div><div class="rc-meter">' + segs + '</div>';
        confHost.style.display = '';
      } else {
        confHost.style.display = 'none';
        confHost.innerHTML = '';
      }
    }
  }

  // Positional peers in board order, shared by the class-standing
  // panel. Null when the board cannot place the player.
  function rkRcPeers(r) {
    if (!r || !r.position || !rkAllPlayers.length) return null;
    var pos = (r.position || '').toUpperCase();
    var peers = rkAllPlayers.filter(function(x) {
      return (x.position || '').toUpperCase() === pos;
    });
    if (peers.length < 2) return null;
    peers.sort(function(a, b) {
      var ar = a.position_rank > 0 ? +a.position_rank : (a.overall_rank > 0 ? +a.overall_rank : 9999);
      var br = b.position_rank > 0 ? +b.position_rank : (b.overall_rank > 0 ? +b.overall_rank : 9999);
      return ar - br;
    });
    var idx = -1;
    for (var i = 0; i < peers.length; i++) {
      if (peers[i].player_id === r.player_id) { idx = i; break; }
    }
    if (idx < 0) return null;
    return { peers: peers, idx: idx, pos: pos };
  }

  // Class Standing panel (rail): position line, overall line, the
  // consensus mock-pick line, and the next player at the position.
  // Each row renders only from data the payloads actually carry.
  function rkRcRenderStanding(r) {
    var host = document.getElementById('rkRcStanding');
    if (!host) return;
    var ctx = rkRcPeers(r);
    var rows = '';
    if (ctx) {
      var myRank = r.position_rank > 0 ? +r.position_rank : ctx.idx + 1;
      var cls = r.draft_class_year || rkDraftYear || '';
      rows += '<div class="rc-kv"><span class="rc-k">Position</span><span class="rc-v">' +
        rkEsc(ctx.pos + myRank) + ' of ' + ctx.peers.length +
        (cls ? ' in the ' + cls + ' class' : '') + '</span></div>';
    }
    if (r.overall_rank != null && r.overall_rank !== '') {
      rows += '<div class="rc-kv"><span class="rc-k">Overall</span>' +
        '<span class="rc-v sky">#' + r.overall_rank + ' overall</span></div>';
    }
    var mockPick = r.projected_pick != null && r.projected_pick !== ''
      ? Math.round(parseFloat(r.projected_pick)) : null;
    if (mockPick != null) {
      var round = r.projected_round != null && r.projected_round !== ''
        ? parseInt(r.projected_round, 10) : Math.ceil(mockPick / 32);
      rows += '<div class="rc-kv"><span class="rc-k">Mock draft</span><span class="rc-v">' +
        'Mock pick ' + mockPick + ' &middot; Round ' + round + '</span></div>';
    }
    var note = '';
    if (ctx && ctx.idx < ctx.peers.length - 1) {
      var nxt = ctx.peers[ctx.idx + 1];
      var nRank = nxt.position_rank > 0 ? +nxt.position_rank : ctx.idx + 2;
      note = '<p class="rc-panel-note">Chased by <strong>' + rkEsc(nxt.name || '') +
        '</strong> (' + rkEsc(ctx.pos + nRank) +
        (nxt.school ? ', ' + rkEsc(nxt.school) : '') + ')</p>';
    }
    if (!rows && !note) { host.style.display = 'none'; host.innerHTML = ''; return; }
    host.innerHTML = '<h3 class="rc-panel-h">Class Standing</h3>' + rows + note;
    host.style.display = '';
  }

  // Comparables (rail): initials disc, name, class/pick/school meta,
  // band chip. Same payload the old modal rendered.
  var rkRcCompsState = { comps: [], legs: {} };
  function rkRcCompPanel(c) {
    var P = rkRcCompsState.legs || {};
    var C = c.components || {};
    var labels = [['production', 'Production'], ['efficiency', 'Efficiency'],
                  ['breakout', 'Breakout'], ['competition', 'Competition'],
                  ['athleticism', 'Athleticism'], ['age', 'Age'], ['capital', 'Draft capital']];
    var rows = labels.map(function(pair) {
      var pv = P[pair[0]], cv = C[pair[0]];
      if (pv == null || pv === '' || cv == null || cv === '') return '';
      pv = Math.round(+pv); cv = Math.round(+cv);
      return '<div class="rc-cmp-leg"><span class="rc-cmp-leg-name">' + pair[1] + '</span>' +
        '<span class="rc-cmp-bars"><i><b class="p" style="width:' + Math.max(0, Math.min(100, pv)) + '%"></b></i>' +
        '<i><b class="c" style="width:' + Math.max(0, Math.min(100, cv)) + '%"></b></i></span>' +
        '<span class="rc-cmp-vals"><b>' + pv + '</b> · ' + cv + '</span></div>';
    }).join('');
    if (!rows) return '<p class="rc-cmp-none">No shared profile data for this comp.</p>';
    return '<div class="rc-cmp-legend">Top bar is the prospect, bottom bar is the comp.</div>' + rows;
  }
  function rkRcRenderComps(comps, prospectLegs, isArchive) {
    rkRcCompsState = { comps: comps || [], legs: prospectLegs || {} };
    var host = document.getElementById('rkRcComps');
    if (!host) return;
    // Archive modals hide this section at open (past classes used
    // to carry no comparables at all); now that the endpoint
    // resolves archive prospects from their stored rows too, the
    // section follows the payload for archive rows: shown when
    // comps exist, kept absent when they do not. Live rows keep
    // the open-time behavior untouched.
    if (isArchive && host.closest) {
      var section = host.closest('.rc-comps-section');
      if (section) section.style.display = comps.length ? '' : 'none';
    }
    if (!comps.length) {
      host.innerHTML = '<div class="rc-empty">No close historical comps found.</div>';
      return;
    }
    host.innerHTML = comps.map(function(c, idx) {
      var meta = [c.draft_class_year,
                  c.actual_pick ? 'Pick ' + c.actual_pick : null,
                  c.school].filter(Boolean).join(' · ');
      var hs = c.headshot || c.headshot_url || '';
      var av = '<span class="rc-comp-av"><i>' + rkEsc(rkInitials(c.name)) + '</i>' +
        (hs ? '<img src="' + rkEsc(hs) + '" alt="" onerror="this.remove()">' : '') + '</span>';
      var sim = c.similarity ? '<span class="rc-comp-sim"><b>' + c.similarity + '%</b> match</span>' : '';
      return '<div class="rc-comp-wrap"><div class="rc-comp" data-comp-idx="' + idx + '">' + av +
        '<div class="rc-comp-info"><div class="rc-comp-name">' + rkEsc(c.name) + '</div>' +
        '<div class="rc-comp-meta">' + rkEsc(meta) + '</div></div>' + sim +
        '<span class="rc-comp-chev"></span></div>' +
        '<div class="rc-comp-panel" hidden></div></div>';
    }).join('');
    host.addEventListener('click', function(ev) {
      var rowEl = ev.target.closest('[data-comp-idx]');
      if (!rowEl || !host.contains(rowEl)) return;
      var wrap = rowEl.parentElement;
      var panel = wrap.querySelector('.rc-comp-panel');
      var comp = rkRcCompsState.comps[+rowEl.getAttribute('data-comp-idx')];
      if (!comp || !panel) return;
      var open = wrap.classList.toggle('open');
      if (open && !panel.innerHTML) panel.innerHTML = rkRcCompPanel(comp);
      panel.hidden = !open;
    });
  }

  // ── Prospect Compare ─────────────────────────────────────────────
  // Head-to-head against any other prospect from either class: the
  // modal body swaps to the compare view (Back restores the report
  // card). Both sides render from the same payloads the report card
  // uses: the opener's rankings row + detail bundle, and the picked
  // player's detail fetched from the same player endpoint. Nothing
  // is estimated: a leg or metric a player lacks renders as a dash
  // or drops its row.
  var RK_CMP_COMPONENTS = [
    { key: 'production', label: 'Production', field: 'production_score' },
    { key: 'efficiency', label: 'Efficiency', field: 'efficiency_score' },
    { key: 'breakout', label: 'Breakout', field: 'breakout_profile_score' },
    { key: 'competition', label: 'Competition', field: 'competition_score' },
    { key: 'utilization', label: 'Utilization', field: 'utilization_score' },
    { key: 'athleticism', label: 'Athleticism', field: 'athleticism_score' },
    { key: 'age', label: 'Age', field: 'age_score' },
    { key: 'capital', label: 'Draft Capital', field: 'projected_draft_capital_score' }
  ];
  var rkCmpState = { left: null, right: null, pool: null };

  function rkCmpCompVal(side, comp) {
    if (!side) return null;
    var d = side.detail || {}, r = side.row || {};
    var cs = d.component_scores || r.component_scores;
    var v = cs ? cs[comp.key] : null;
    if (v == null || v === '') v = d[comp.field];
    if (v == null || v === '') v = r[comp.field];
    if (v == null || v === '' || isNaN(+v)) return null;
    return +v;
  }

  // Picker pool: every stored prospect from both classes, from the
  // combined board. Archive rows are excluded (no detail payload to
  // compare against). Cached after the first load; the board on
  // screen is the fallback when the fetch fails.
  function rkCmpPoolRows(cb) {
    if (rkCmpState.pool) { cb(rkCmpState.pool); return; }
    fetch('/api/prospects/rankings?year=all')
      .then(function(res){ return res.json(); })
      .then(function(data) {
        var rows = ((data && data.rankings) || []).filter(function(x) {
          return x && x.player_id && !x.archive;
        });
        rkCmpState.pool = rows.length ? rows : rkAllPlayers.slice();
        cb(rkCmpState.pool);
      })
      .catch(function() {
        rkCmpState.pool = rkAllPlayers.slice();
        cb(rkCmpState.pool);
      });
  }

  function rkCmpTile(side) {
    var r = (side && side.row) || {};
    var d = (side && side.detail) || {};
    var hs = r.espnHeadshot || r.headshot_url || d.espnHeadshot || d.headshot_url || '';
    return '<span class="rc-comp-av rc-cmp-av"><i>' +
      rkEsc(rkRcInitials(r.name || '')) + '</i>' +
      (hs ? '<img src="' + rkEsc(hs) + '" alt="" onerror="this.remove()">' : '') + '</span>';
  }

  function rkCmpFaceSide(side) {
    if (!side) {
      return '<div class="rc-cmp-side rc-cmp-side-empty">' +
        '<span class="rc-comp-av rc-cmp-av"><i>?</i></span>' +
        '<div class="rc-cmp-pname">Pick a prospect</div>' +
        '<div class="rc-cmp-pmeta">Search above to compare</div></div>';
    }
    var r = side.row || {}, d = side.detail || {};
    var g = rkRcGradeOf(r, d);
    var meta = [(r.position || '').toUpperCase(), r.school,
      r.draft_class_year ? r.draft_class_year + ' Class' : '']
      .filter(Boolean).join(' · ');
    return '<div class="rc-cmp-side">' + rkCmpTile(side) +
      '<div class="rc-cmp-pname">' + rkEsc(r.name || '') + '</div>' +
      '<div class="rc-cmp-pmeta">' + rkEsc(meta) + '</div>' +
      '<div class="rc-cmp-pgrade">' + (g == null ? '-' : g.toFixed(1)) + '</div>' +
      '<div class="rc-cmp-pgrade-label">Prospect Grade</div></div>';
  }

  function rkCmpRender() {
    var view = document.getElementById('rkCompareView');
    if (!view || view.style.display === 'none') return;
    var L = rkCmpState.left, R = rkCmpState.right;
    var pickName = document.getElementById('rkCmpPickName');
    if (pickName) pickName.textContent = L ? (L.row.name || '') : '';
    var face = document.getElementById('rkCmpFace');
    if (face) {
      face.innerHTML = '<div class="rc-cmp-face">' + rkCmpFaceSide(L) +
        '<div class="rc-cmp-vs">vs</div>' + rkCmpFaceSide(R) + '</div>';
    }
    var barsSec = document.getElementById('rkCmpBarsSection');
    var advSec = document.getElementById('rkCmpAdvSection');
    var detSec = document.getElementById('rkCmpDetailsSection');
    var notesSec = document.getElementById('rkCmpNotesSection');
    if (!R) {
      [barsSec, advSec, detSec, notesSec].forEach(function(s) { if (s) s.style.display = 'none'; });
      return;
    }
    // Component head-to-head: only legs both players carry.
    var barRows = [];
    RK_CMP_COMPONENTS.forEach(function(comp) {
      var lv = rkCmpCompVal(L, comp), rv = rkCmpCompVal(R, comp);
      if (lv == null || rv == null) return;
      var li = Math.round(lv), ri = Math.round(rv);
      var lw = Math.max(0, Math.min(100, li)), rw = Math.max(0, Math.min(100, ri));
      barRows.push('<div class="rc-cmp2-row">' +
        '<span class="rc-cmp2-val l' + (li >= ri ? ' win' : '') + '">' + li + '</span>' +
        '<span class="rc-cmp2-bar l"><i class="' + (li >= ri ? 'win' : 'dim') +
          '" style="width:' + lw + '%"></i></span>' +
        '<span class="rc-cmp2-label">' + rkEsc(comp.label) + '</span>' +
        '<span class="rc-cmp2-bar r"><i class="' + (ri >= li ? 'win' : 'dim') +
          '" style="width:' + rw + '%"></i></span>' +
        '<span class="rc-cmp2-val r' + (ri >= li ? ' win' : '') + '">' + ri + '</span></div>');
    });
    var bars = document.getElementById('rkCmpBars');
    if (bars) bars.innerHTML = barRows.length ? barRows.join('')
      : '<div class="rc-empty">No shared component scores.</div>';
    if (barsSec) barsSec.style.display = '';
    // Advanced metrics: both detail arrays merged by label, in the
    // left player's order with right-only labels appended. The side
    // with the higher percentile reads bold; a player missing the
    // metric gets a dash.
    function advOf(side) {
      var dd = (side && side.detail) || {};
      return ((dd.advanced) || []).filter(function(a) {
        return a && a.raw != null && !a.component;
      });
    }
    var byLabel = {}, order = [];
    advOf(L).forEach(function(a) { byLabel[a.label] = { l: a }; order.push(a.label); });
    advOf(R).forEach(function(a) {
      if (byLabel[a.label]) byLabel[a.label].r = a;
      else { byLabel[a.label] = { r: a }; order.push(a.label); }
    });
    var adv = document.getElementById('rkCmpAdv');
    if (adv) {
      adv.innerHTML = order.length ? order.map(function(label) {
        var pair = byLabel[label];
        var lp = pair.l && pair.l.percentile != null && !isNaN(+pair.l.percentile) ? +pair.l.percentile : null;
        var rp = pair.r && pair.r.percentile != null && !isNaN(+pair.r.percentile) ? +pair.r.percentile : null;
        var both = lp != null && rp != null;
        var lHtml = pair.l
          ? '<span class="rc-cmp3-val l' + (both && lp >= rp ? ' win' : '') + '">' + rkEsc(pair.l.raw) + '</span>'
          : '<span class="rc-cmp3-val l rc-cmp3-dash">&ndash;</span>';
        var rHtml = pair.r
          ? '<span class="rc-cmp3-val r' + (both && rp >= lp ? ' win' : '') + '">' + rkEsc(pair.r.raw) + '</span>'
          : '<span class="rc-cmp3-val r rc-cmp3-dash">&ndash;</span>';
        return '<div class="rc-cmp3-row">' + lHtml +
          '<span class="rc-cmp3-label">' + rkEsc(label) + '</span>' + rHtml + '</div>';
      }).join('') : '<div class="rc-empty">No advanced metrics for this pair.</div>';
    }
    if (advSec) advSec.style.display = '';
    // Details: class standing, age, height, weight. Detail values
    // win over the row's (the combined board's ranks are combined
    // ranks; the detail carries class ranks).
    function merged(side) {
      var out = {}, k;
      var rr = (side && side.row) || {}, dd = (side && side.detail) || {};
      for (k in rr) out[k] = rr[k];
      for (k in dd) { if (dd[k] != null && dd[k] !== '') out[k] = dd[k]; }
      return out;
    }
    function standing(side) {
      var m = merged(side);
      var pos = (m.position || '').toUpperCase();
      var yr = m.draft_class_year ? m.draft_class_year + ' class' : '';
      if (m.position_rank && m.position_class_size) {
        return pos + m.position_rank + ' of ' + m.position_class_size + (yr ? ' · ' + yr : '');
      }
      var lbl = rkPosRankLabel((side && side.row) || {});
      return lbl ? lbl + (yr ? ' · ' + yr : '') : '';
    }
    function ageStr(side) {
      var n = parseFloat(merged(side).age);
      return isNaN(n) ? '' : n.toFixed(1) + ' yrs';
    }
    function detVal(v, side) {
      return v ? '<span class="rc-cmp3-val ' + side + '">' + rkEsc(v) + '</span>'
               : '<span class="rc-cmp3-val ' + side + ' rc-cmp3-dash">&ndash;</span>';
    }
    var det = document.getElementById('rkCmpDetails');
    if (det) {
      det.innerHTML = [
        ['Class Standing', standing(L), standing(R)],
        ['Age', ageStr(L), ageStr(R)],
        ['Height', rkHeightStr(merged(L)), rkHeightStr(merged(R))],
        ['Weight', rkWeightStr(merged(L)), rkWeightStr(merged(R))]
      ].map(function(row) {
        return '<div class="rc-cmp3-row">' + detVal(row[1], 'l') +
          '<span class="rc-cmp3-label">' + row[0] + '</span>' + detVal(row[2], 'r') + '</div>';
      }).join('');
    }
    if (detSec) detSec.style.display = '';
    // Scouting Notes: the same key_reasons lines the report card
    // renders, side by side under each player's name. A player with
    // no notes gets a muted dash line, never an empty column.
    var notes = document.getElementById('rkCmpNotes');
    if (notes) {
      notes.innerHTML = '<div class="rc-cmp-notes">' +
        rkCmpNoteCol(L) + rkCmpNoteCol(R) + '</div>';
    }
    if (notesSec) notesSec.style.display = '';
  }

  // One player's compare-notes column: name header, then the note
  // lines parsed exactly as rkRcRenderNotes parses them (same
  // source, same filters, same cap).
  function rkCmpNoteCol(side) {
    var r = (side && side.row) || {}, d = (side && side.detail) || {};
    var src = d.key_reasons || r.key_reasons || '';
    var lines = String(src).split('\\n')
      .map(function(l) { return l.trim().replace(/^[·\\-•*]\\s*/, ''); })
      .filter(function(l) { return l && !/projected pick/i.test(l); })
      .slice(0, 5);
    var body = lines.length
      ? '<ul class="rc-cmp-note-list">' + lines.map(function(l) {
          return '<li>' + rkEsc(l) + '</li>';
        }).join('') + '</ul>'
      : '<p class="rc-cmp-note-none">&ndash;</p>';
    return '<div class="rc-cmp-note-col">' +
      '<div class="rc-cmp-note-name">' + rkEsc(r.name || '') + '</div>' + body + '</div>';
  }

  function rkCmpRenderResults(q) {
    var host = document.getElementById('rkCmpResults');
    if (!host) return;
    var pool = rkCmpState.pool || [];
    var query = String(q || '').trim().toLowerCase();
    var leftId = rkCmpState.left && rkCmpState.left.row.player_id;
    var rightId = rkCmpState.right && rkCmpState.right.row.player_id;
    var rows = pool.filter(function(x) {
      if (!x || x.player_id === leftId) return false;
      if (!query) return true;
      return (x.name || '').toLowerCase().indexOf(query) >= 0 ||
             (x.school || '').toLowerCase().indexOf(query) >= 0;
    }).slice(0, 40);
    if (!rows.length) {
      host.innerHTML = '<div class="rc-cmp-opt-empty">No prospects found.</div>';
      host.style.display = '';
      return;
    }
    host.innerHTML = rows.map(function(x) {
      var g = rkRcGradeOf(x, null);
      var meta = [(x.position || '').toUpperCase(), x.school, x.draft_class_year]
        .filter(Boolean).join(' · ');
      return '<div class="rc-cmp-opt' + (x.player_id === rightId ? ' sel' : '') +
        '" data-cmp-pick="' + rkEsc(x.player_id) + '">' +
        '<span class="rc-cmp-opt-main"><span class="rc-cmp-opt-name">' +
          rkEsc(x.name || '') + '</span>' +
        '<span class="rc-cmp-opt-meta">' + rkEsc(meta) + '</span></span>' +
        '<span class="rc-cmp-opt-grade">' + (g == null ? '' : g.toFixed(1)) + '</span></div>';
    }).join('');
    host.style.display = '';
  }

  function rkCmpPick(pid) {
    var row = null;
    (rkCmpState.pool || []).forEach(function(x) { if (x.player_id === pid) row = x; });
    if (!row) return;
    rkCmpState.right = { row: row, detail: null };
    var input = document.getElementById('rkCmpSearch');
    if (input) input.value = row.name || '';
    var host = document.getElementById('rkCmpResults');
    if (host) host.style.display = 'none';
    rkCmpRender();
    var yearQ = row.draft_class_year || rkDraftYear || '';
    fetch('/api/prospects/player/' + encodeURIComponent(pid) + '?year=' + encodeURIComponent(yearQ))
      .then(function(res){ return res.json(); })
      .then(function(d) {
        if (rkCmpState.right && rkCmpState.right.row.player_id === pid) {
          rkCmpState.right.detail = d || {};
          rkCmpRender();
        }
      })
      .catch(function() {});
  }

  function rkCmpBuildView(view) {
    view.innerHTML =
      '<div class="rc-cmp-view">' +
        '<div class="rc-cmp-top">' +
          '<button class="rc-cmp-btn" data-cmp-back="1">&larr; Back</button>' +
          '<span class="rc-cmp-title">Compare Prospects</span>' +
          '<button class="rc-icon-btn rc-cmp-close" onclick="rkCloseModal()" aria-label="Close">&times;</button>' +
        '</div>' +
        '<div class="rc-cmp-picker">' +
          '<div class="rc-cmp-pick-fixed" id="rkCmpPickName"></div>' +
          '<button class="rc-cmp-btn" data-cmp-swap="1">Swap</button>' +
          '<div class="rc-cmp-search">' +
            '<input id="rkCmpSearch" type="text" placeholder="Search prospects" autocomplete="off">' +
            '<div class="rc-cmp-results" id="rkCmpResults" style="display:none"></div>' +
          '</div>' +
        '</div>' +
        '<div id="rkCmpFace"></div>' +
        '<section class="rc-section" id="rkCmpBarsSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Component Scores</h3></div>' +
          '<div id="rkCmpBars"></div>' +
        '</section>' +
        '<section class="rc-section" id="rkCmpAdvSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Advanced Metrics</h3></div>' +
          '<div id="rkCmpAdv"></div>' +
        '</section>' +
        '<section class="rc-section" id="rkCmpDetailsSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Details</h3></div>' +
          '<div id="rkCmpDetails"></div>' +
        '</section>' +
        '<section class="rc-section" id="rkCmpNotesSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Scouting Notes</h3></div>' +
          '<div id="rkCmpNotes"></div>' +
        '</section>' +
      '</div>';
    view.querySelector('[data-cmp-back]').addEventListener('click', rkCmpClose);
    view.querySelector('[data-cmp-swap]').addEventListener('click', function() {
      if (!rkCmpState.right) return;
      var t = rkCmpState.left;
      rkCmpState.left = rkCmpState.right;
      rkCmpState.right = t;
      var input = document.getElementById('rkCmpSearch');
      if (input) input.value = rkCmpState.right ? (rkCmpState.right.row.name || '') : '';
      rkCmpRender();
    });
    var input = view.querySelector('#rkCmpSearch');
    input.addEventListener('input', function() { rkCmpRenderResults(input.value); });
    input.addEventListener('focus', function() { rkCmpRenderResults(input.value); });
    input.addEventListener('blur', function() {
      setTimeout(function() {
        var host = document.getElementById('rkCmpResults');
        if (host) host.style.display = 'none';
      }, 150);
    });
    view.querySelector('#rkCmpResults').addEventListener('mousedown', function(ev) {
      var opt = ev.target.closest('[data-cmp-pick]');
      if (opt) rkCmpPick(opt.getAttribute('data-cmp-pick'));
    });
  }

  function rkCmpOpen() {
    var content = document.getElementById('rkModalContent');
    var view = document.getElementById('rkCompareView');
    if (!content || !view) return;
    rkCmpBuildView(view);
    Array.prototype.forEach.call(content.children, function(ch) {
      if (ch !== view) ch.style.display = 'none';
    });
    view.style.display = '';
    content.scrollTop = 0;
    rkCmpRender();
    rkCmpPoolRows(function() {});
  }

  function rkCmpClose() {
    var content = document.getElementById('rkModalContent');
    var view = document.getElementById('rkCompareView');
    if (!content || !view) return;
    view.style.display = 'none';
    Array.prototype.forEach.call(content.children, function(ch) {
      if (ch !== view) ch.style.display = '';
    });
    content.scrollTop = 0;
  }

  // Grade Breakdown: the four component SCORES (the stored leg
  // scores themselves), as two-line rows. This panel used to print
  // component percentiles, whose production driver ranked a
  // different season than the leg prices, and a generated read line
  // converted that artifact into a false scouting claim (the Becker
  // display audit, 2026-11-28): both are gone. Production carries a
  // one-line basis naming the season it was priced from. A component
  // with no score hides its row; the section hides when none survive.
  var RK_RC_COMPONENTS = [
    { key: 'production', label: 'Production' },
    { key: 'efficiency', label: 'Efficiency' },
    { key: 'breakout', label: 'Breakout' },
    { key: 'competition', label: 'Competition' }
  ];

  // Component scores: the detail bundle's component_scores win; the
  // payload's own stored leg-score fields are the first-paint
  // fallback (same fields, same values).
  function rkComponentScores(r, d) {
    if (d && d.component_scores) return d.component_scores;
    var map = { production: 'production_score', efficiency: 'efficiency_score',
                breakout: 'breakout_profile_score', competition: 'competition_score' };
    var out = {};
    Object.keys(map).forEach(function(k) {
      var v = (d && d[map[k]] != null && d[map[k]] !== '') ? d[map[k]]
        : (r ? r[map[k]] : null);
      if (v != null && v !== '') out[k] = v;
    });
    return out;
  }

  function rkRcRenderGrade(r, d) {
    var host = document.getElementById('rkRcGradeBreakdown');
    var section = document.getElementById('rkRcGradeSection');
    if (!host) return;
    var scores = rkComponentScores(r, d);
    var rows = [];
    RK_RC_COMPONENTS.forEach(function(c) {
      var v = scores ? scores[c.key] : null;
      if (v == null || v === '' || isNaN(+v)) return;
      rows.push({ key: c.key, label: c.label, score: Math.round(+v) });
    });
    if (!rows.length) {
      host.innerHTML = '';
      if (section) section.style.display = 'none';
      return;
    }
    var basis = (d && d.production_basis) || '';
    var html = rows.map(function(x) {
      var w = Math.max(0, Math.min(100, x.score));
      var out = '<div class="rc-gb-row"><div class="rc-gb-line1"><span class="rc-gb-name">' +
        rkEsc(x.label) + '</span><span class="rc-gb-val">' + x.score + '</span></div>' +
        '<span class="rc-mbar"><i style="width:' + w + '%"></i></span>';
      if (x.key === 'production' && basis) {
        out += '<p class="rc-gb-basis">' + rkEsc(basis) + '</p>';
      }
      return out + '</div>';
    }).join('');
    host.innerHTML = html;
    var side = document.getElementById('rkRcGradeSide');
    if (side) side.textContent = 'Component scores';
    if (section) section.style.display = '';
  }

  // Production by Year: the primary per-game rate for every stored
  // season, scaled to the peak; the in-progress season's bar is sky
  // and labeled. Trend chip compares the first and latest seasons.
  function rkRcRenderChart(r, d) {
    var host = document.getElementById('rkRcChart');
    if (!host) return;
    var lines = ((d && d.season_lines) || []).filter(function(l) { return l.rate != null; });
    var trend = document.getElementById('rkRcTrend');
    if (!lines.length) {
      host.innerHTML = '<div class="rc-empty">No season rates yet.</div>';
      if (trend) { trend.style.display = 'none'; trend.innerHTML = ''; }
      return;
    }
    var peak = 0;
    lines.forEach(function(l) { if (+l.rate > peak) peak = +l.rate; });
    var cols = 'repeat(' + lines.length + ', 1fr)';
    // Bars scale to the peak rate: a 120px ceiling on phones (the
    // value label rides above the bar inside the column, so the
    // tallest season never crowds the section head), 168px on
    // wider layouts.
    var maxH = window.innerWidth <= 860 ? 120 : 168;
    var bars = '', labels = '';
    lines.forEach(function(l) {
      var h = peak > 0 ? Math.max(14, Math.round((+l.rate) / peak * maxH)) : 14;
      bars += '<div class="rc-barcol"><div class="rc-barval' +
        (l.in_progress ? ' live' : '') + '">' + (+l.rate).toFixed(1) + '</div>' +
        '<div class="rc-bar' + (l.in_progress ? ' live' : '') +
        '" style="height:' + h + 'px"></div></div>';
      var detail = [l.team, l.gp != null ? l.gp + ' games' : '']
        .filter(Boolean).join(' · ');
      labels += '<div class="rc-barlab"><div class="rc-yr' +
        (l.in_progress ? ' liveyr' : '') + '">' + l.season + '</div>' +
        (detail ? '<div class="rc-detail">' + rkEsc(detail) + '</div>' : '') +
        '</div>';
    });
    host.innerHTML =
      '<p class="rc-subline">' + rkEsc(lines[0].rate_label || '') + ', by season</p>' +
      '<div class="rc-chart" style="grid-template-columns:' + cols + '">' + bars + '</div>' +
      '<div class="rc-barlabels" style="grid-template-columns:' + cols + '">' + labels + '</div>';
    if (trend) {
      var t = '';
      if (lines.length >= 2) {
        var f = lines[0], last = lines[lines.length - 1];
        if (+f.rate > 0) {
          var chg = Math.round(((+last.rate) - (+f.rate)) / (+f.rate) * 100);
          if (Math.abs(chg) >= 1) {
            t = 'Trend <b>' + (chg > 0 ? '+' : '') + chg + '% per-game vs ' + f.season + '</b>';
            trend.className = 'rc-trend' + (chg > 0 ? '' : ' down');
          }
        }
      }
      trend.innerHTML = t;
      trend.style.display = t ? '' : 'none';
    }
  }

  // Per-season dominator (fraction) from the detail bundle's
  // advanced_seasons, keyed by season year.
  function rkRcDomBySeason(d) {
    var by = {};
    ((d && d.advanced_seasons) || []).forEach(function(a) {
      if (a && a.season != null && a.dominator != null && a.dominator !== '') {
        by[a.season] = +a.dominator;
      }
    });
    return by;
  }

  // Year-over-year change of the primary per-game rate, as a signed
  // rounded percent; null when it cannot be computed or is flat.
  function rkRcRateDelta(lines, idx) {
    if (idx <= 0) return null;
    var prev = lines[idx - 1], cur = lines[idx];
    if (!prev || prev.rate == null || cur.rate == null || +prev.rate <= 0) return null;
    var dlt = Math.round(((+cur.rate) - (+prev.rate)) / (+prev.rate) * 100);
    return dlt !== 0 ? dlt : null;
  }

  function rkRcDeltaHtml(dlt) {
    if (dlt === null) return '';
    return '<span class="rc-yds-delta' + (dlt < 0 ? ' neg' : '') + '">' +
      (dlt > 0 ? '+' : '') + dlt + '%</span>';
  }

  // Season Lines, phone rendering: a strict grid of Season | GP |
  // Tgt/G | Yds/G | Yds/Rec | Dom | Prod on shared column edges. Columns
  // with no data anywhere stay out (the Dom column hides when no
  // season carries a dominator); the live season reads from its
  // tinted row and sky year alone, no pill.
  function rkRcSeasonGrid(lines, d, domBy) {
    var cols = (d && d.season_line_columns) || [];
    function colByLabel(re) {
      for (var i = 0; i < cols.length; i++) {
        if (re.test(cols[i].label || '')) return cols[i];
      }
      return null;
    }
    function cellVal(l, c) {
      var v = (l.cells || {})[c.key];
      return v != null ? (+v).toFixed(c.dp || 1) : '-';
    }
    var plan = [
      { h: 'Season', w: 'minmax(60px,1fr)', cls: 'rc-sg-season',
        val: function(l) { return String(l.season); } },
      { h: 'GP', w: '22px',
        val: function(l) { return l.gp != null ? String(l.gp) : '-'; } }
    ];
    var tgtCol = colByLabel(new RegExp('^Tgt/G$'));
    if (tgtCol) {
      plan.push({ h: 'Tgt/G', w: '37px',
        val: function(l) { return cellVal(l, tgtCol); } });
    }
    plan.push({ h: 'Yds/G', w: '42px', yds: true,
      val: function(l) { return l.rate != null ? (+l.rate).toFixed(1) : '-'; } });
    var yprCol = colByLabel(new RegExp('^Yds/(Rec|Carry)$'));
    if (yprCol) {
      plan.push({ h: yprCol.label, w: '50px',
        val: function(l) { return cellVal(l, yprCol); } });
    }
    var showDom = lines.some(function(l) { return domBy[l.season] != null; });
    if (showDom) {
      plan.push({ h: 'Dom', w: '30px',
        val: function(l) {
          var v = domBy[l.season];
          return v != null ? Math.round(v * 100) + '%' : '-';
        } });
    }
    // Prod column: the priced season's production price with a
    // plain "Priced" text marker under it; muted dash elsewhere.
    plan.push({ h: 'Prod', w: '34px', html: true,
      val: function(l) {
        return (l.priced && l.prod_price != null)
          ? (+l.prod_price).toFixed(1) + '<br><span class="rc-priced">Priced</span>'
          : '<span class="rc-prod-dash">-</span>';
      } });
    var tpl = plan.map(function(c) { return c.w; }).join(' ');
    var html = '<div class="rc-sg-row rc-sg-head" style="grid-template-columns:' + tpl + '">' +
      plan.map(function(c) {
        return '<span class="rc-sg-h' + (c.cls ? ' ' + c.cls : '') +
          '" data-col="' + rkEsc(c.h) + '">' + rkEsc(c.h) + '</span>';
      }).join('') + '</div>';
    lines.forEach(function(l, idx) {
      html += '<div class="rc-sg-row' + (l.in_progress ? ' live' : '') +
        (idx === lines.length - 1 ? ' rc-sg-last' : '') +
        '" style="grid-template-columns:' + tpl + '">' +
        plan.map(function(c) {
          var inner = c.html ? c.val(l) : rkEsc(c.val(l));
          if (c.yds) {
            var dlt = rkRcRateDelta(lines, idx);
            if (dlt !== null) {
              inner = '<span class="rc-yds-val">' + inner + '</span>' +
                rkRcDeltaHtml(dlt);
            }
          }
          return '<span class="rc-sg-c' + (c.cls ? ' ' + c.cls : '') +
            '" data-col="' + rkEsc(c.h) + '">' + inner + '</span>';
        }).join('') + '</div>';
    });
    return html;
  }

  // Season Lines: the desktop table (the overview column set from
  // the API's season_line_columns, per-game rates only, IN PROGRESS
  // pill on the live season, a Dom column and a quiet YoY delta in
  // the rate column) plus the phone grid. Each layout shows one.
  function rkRcRenderSeasonTable(r, d) {
    var host = document.getElementById('rkRcSeasonTable');
    if (!host) return;
    var lines = (d && d.season_lines) || [];
    // Archive modals hide this section at open (past classes used
    // to carry no season lines at all); now that archive details
    // can carry them, the section follows the payload for archive
    // rows: shown when lines exist, kept absent when they do not.
    // Live rows keep the open-time behavior untouched.
    if (r && r.archive && host.closest) {
      var section = host.closest('.rc-sec-season');
      if (section) section.style.display = lines.length ? '' : 'none';
    }
    if (!lines.length) {
      host.innerHTML = '<div class="rc-empty">No season lines yet.</div>';
      return;
    }
    var cols = (d && d.season_line_columns) || [];
    var useCols = cols.filter(function(c) { return c.ov; });
    if (!useCols.length) {
      useCols = [{ key: '__rate', label: lines[0].rate_label || '', dp: 1 }];
    }
    var domBy = rkRcDomBySeason(d);
    var showDom = lines.some(function(l) { return domBy[l.season] != null; });
    // The rate column is the overview column whose label matches
    // the primary rate's label (WR/TE/QB); where no column carries
    // it (RB scrimmage rate), the desktop table skips the delta.
    var rateColIdx = -1;
    useCols.forEach(function(c, ci) {
      if (rateColIdx < 0 && c.label && c.label === lines[0].rate_label) rateColIdx = ci;
    });
    var html = '<div class="rk-table-scroll rc-season-desktop"><table class="rc-table"><thead><tr>' +
      '<th>Season</th><th>GP</th>' +
      useCols.map(function(c) { return '<th>' + rkEsc(c.label) + '</th>'; }).join('') +
      (showDom ? '<th>Dom</th>' : '') +
      '<th>Prod</th>' +
      '</tr></thead><tbody>';
    lines.forEach(function(l, li) {
      html += '<tr' + (l.in_progress ? ' class="live"' : '') + '><td>' + l.season +
        '</td>' +
        '<td>' + (l.gp != null ? l.gp : '-') + '</td>' +
        useCols.map(function(c, ci) {
          var v = c.key === '__rate' ? l.rate : (l.cells || {})[c.key];
          var txt = v != null ? (+v).toFixed(c.dp || 1) : '-';
          if (ci === rateColIdx) {
            var dlt = rkRcRateDelta(lines, li);
            if (dlt !== null) {
              return '<td><span class="rc-yds-val">' + txt + '</span>' +
                rkRcDeltaHtml(dlt) + '</td>';
            }
          }
          return '<td>' + txt + '</td>';
        }).join('') +
        (showDom
          ? '<td>' + (domBy[l.season] != null
              ? Math.round(domBy[l.season] * 100) + '%' : '-') + '</td>'
          : '') +
        // Prod column: only the priced season carries its production
        // price, with a plain "Priced" text marker; every other
        // season shows a muted dash.
        (l.priced && l.prod_price != null
          ? '<td>' + (+l.prod_price).toFixed(1) +
            ' <span class="rc-priced">Priced</span></td>'
          : '<td><span class="rc-prod-dash">-</span></td>') +
        '</tr>';
    });
    html += '</tbody></table></div>' +
      '<div class="rc-season-grid">' + rkRcSeasonGrid(lines, d, domBy) + '</div>';
    host.innerHTML = html;
  }

  // Game Log: the stored per-game lines (play-by-play counted) for
  // the payload's logs season, in a collapsible section that starts
  // collapsed: a 12-plus-row table mid-modal must not push the
  // Target Map and Metric Breakdown a full screen down. The toggle
  // is the section head itself; expanding flips aria-expanded and
  // unhides the body. No gated games -> the section stays hidden.
  function rkRcRenderGameLog(r, d) {
    var section = document.getElementById('rkRcGameLogSection');
    var host = document.getElementById('rkRcGameLog');
    if (!section || !host) return;
    var pbp = (d && d.pbp_derived) || null;
    var games = (pbp && pbp.games) || [];
    if (!games.length) {
      section.style.display = 'none';
      host.innerHTML = '';
      return;
    }
    var pos = (r.position || '').toUpperCase();
    var cols = pos === 'QB'
      ? [['pass_yds', 'Pass Yds'], ['pass_td', 'Pass TD'], ['rush_yds', 'Rush Yds'], ['rush_td', 'Rush TD']]
      : pos === 'RB'
        ? [['rush_yds', 'Rush Yds'], ['rush_td', 'Rush TD'], ['rec_yds', 'Rec Yds'], ['rec_td', 'Rec TD']]
        : [['rec_yds', 'Rec Yds'], ['rec_td', 'Rec TD'], ['rush_yds', 'Rush Yds'], ['rush_td', 'Rush TD']];
    var html = '<div class="rk-table-scroll"><table class="rc-table rc-gamelog-table"><thead><tr>' +
      '<th>Opponent</th>' +
      cols.map(function(c) { return '<th>' + c[1] + '</th>'; }).join('') +
      '</tr></thead><tbody>';
    games.forEach(function(g) {
      html += '<tr><td>' + rkEsc(g.opp || '') + '</td>' +
        cols.map(function(c) { return '<td>' + (g[c[0]] != null ? g[c[0]] : 0) + '</td>'; }).join('') +
        '</tr>';
    });
    html += '</tbody></table></div>';
    host.innerHTML = html;
    var meta = document.getElementById('rkRcGameLogMeta');
    if (meta) {
      meta.textContent = (pbp.logs_season ? pbp.logs_season + ' season · ' : '') +
        games.length + (games.length === 1 ? ' game' : ' games');
    }
    section.style.display = '';
  }

  // Metric Breakdown groups: every advanced row the API builds for
  // the position lands in exactly one group by its nature; a row the
  // map does not name falls to Context. Component-score rows never
  // render here (they are grades, not stored-stat metrics).
  var RK_RC_GROUPS = [
    { label: 'Production', keys: ['Dominator', 'Best Dominator', 'Mkt Share', 'Market Share',
        'Best Mkt Share', 'Best TD Share',
        'TD Share', 'Rec Yds/Gm', 'Rec Yds/Game', 'Scrim Yds/Gm', 'Rush Yds/Gm', 'Rush TDs',
        'Best Scrim Yds/Gm', 'Best Rush Yds/Gm', 'Best Rush TDs'] },
    { label: 'Efficiency', keys: ['Yds/Rec', 'Career Yds/Rec', 'Catch%', 'Catch Rate',
        'Best Yds/Rec', 'Best Catch%', 'Best Yds/Carry', 'Best Cmp%', 'Best TD:INT',
        'Best Yds/Att', 'Best AY/A',
        'Yds/Carry', 'Cmp%', 'TD:INT', 'Yds/Att', 'AY/A', 'WEPA',
        'Carries of 12+ yards', 'Carries of 20+ yards', 'Stuff rate vs. teammates',
        'Air yards per catch', 'YAC per reception'] },
    { label: 'Context', keys: ['Breakout Age', 'Tgt/Gm', 'Best Tgt/Gm', 'Targets/Game', 'Speed Score',
        'Median game', 'Boom games', 'Vs top-10 defenses', 'Top-3 play share'] },
    { label: 'Usage', keys: ['Red-zone target share', 'Red-zone carry share',
        'Carries inside the 5', 'Third-down target share', 'Third-down carry share',
        'Targets while trailing', 'Carries while trailing'] }
  ];

  // One line per metric: name, value, then the percentile bar and
  // label where the row has one (a row without a percentile renders
  // no bar at all, never an empty track or a dash).  A leading
  // "N of M" in a derived row's detail is the fraction behind its
  // share value and rides the value as muted same-line text; every
  // other detail is provenance, stated once over the section by
  // rkRcRenderMetrics instead of stacked under each name.
  function rkRcMetricRow(a) {
    var pct = a.percentile != null && a.percentile !== '' && !isNaN(+a.percentile)
      ? +a.percentile : null;
    var frac = null;
    if (a.detail) {
      var fm = /^(\\d+) of (\\d+)\\b/.exec(String(a.detail));
      if (fm) frac = fm[1] + ' of ' + fm[2];
    }
    return '<div class="rc-metric-row' + (pct == null ? ' rc-row-nopct' : '') + '">' +
      '<span class="rc-m-name">' + rkEsc(a.label) + '</span>' +
      '<span class="rc-m-val">' + rkEsc(a.raw) +
        (frac ? '<span class="rc-m-frac"> &middot; ' + frac + '</span>' : '') +
      '</span>' +
      (pct != null
        ? '<span class="rc-mbar"><i style="width:' + pct + '%"></i></span>' +
          '<span class="rc-mpct' + (pct >= 90 ? ' high' : '') + '">' +
            rkOrdinal(pct) + '<span class="rc-mpct-word"> percentile</span></span>'
        : '') +
      '</div>';
  }

  // Conference for the Context group's Competition row: the latest
  // completed season's stored conference (the same season the old
  // percentile panel anchored its Competition sub-line to).
  function rkRcConference(d) {
    var lines = (d && d.season_lines) || [];
    var line = null;
    for (var i = lines.length - 1; i >= 0; i--) {
      if (!lines[i].in_progress) { line = lines[i]; break; }
    }
    if (!line && lines.length) line = lines[lines.length - 1];
    if (!line) return '';
    var srow = null;
    ((d && d.seasons) || []).forEach(function(s) {
      if (s.season == line.season) srow = s;
    });
    return srow && srow.conference ? String(srow.conference) : '';
  }

  // Target map: targets by depth x direction for the detail's
  // target_zones season (WR/TE only).  The section renders only when
  // the splits cover at least 60% of the games he played; otherwise
  // it stays hidden outright, never shown as a partial placeholder.
  function rkRcRenderTargetMap(r, d) {
    var section = document.getElementById('rkRcTargetMapSection');
    var host = document.getElementById('rkRcTargetMap');
    if (!section || !host) return;
    var pos = (r.position || '').toUpperCase();
    var z = d && d.target_zones;
    var classified = 0;
    if (z && z.cells) z.cells.forEach(function(c) { classified += c.targets || 0; });
    var ok = z && (pos === 'WR' || pos === 'TE') && z.games_played > 0 &&
      z.games_covered >= 0.6 * z.games_played && classified > 0;
    if (!ok) { section.style.display = 'none'; host.innerHTML = ''; return; }
    var tm = z.target_map;
    if (tm && tm.zones && typeof _cmpRoleMapHTML === 'function' &&
        typeof _roleDrawHeat === 'function' &&
        typeof _cmpRoleState === 'function') {
      // Parity composition (migration 069): render the Roles target
      // map itself - same shell, heat surface and summary strip -
      // registered where its mode toggle and zone popover look
      // payloads up (the prospect id is a non-numeric slug, so it
      // can never collide with an NFL player id in the registry).
      // The shell carries its own "Target map" head, so the
      // section's sec-head hides on this path only.  The coverage
      // line stays under the canvas: college splits are
      // coverage-gated in a way NFL play-by-play is not.
      var pid = String(r.player_id || '');
      var view = { player_id: pid, target_map: tm };
      window._roleDataByPid = window._roleDataByPid || {};
      window._roleDataByPid[pid] = view;
      var head = section.querySelector('.rc-sec-head');
      if (head) head.style.display = 'none';
      host.innerHTML = _cmpRoleMapHTML(view, false) +
        '<p class="rc-zmap-cap">' + z.season + ' season &middot; from ' +
        z.games_covered + ' of ' + z.games_played + ' games</p>';
      section.style.display = '';
      var canvas = host.querySelector('canvas[data-rolecanvas]');
      if (canvas) {
        _roleDrawHeat(canvas, view,
                      _cmpRoleState().mapMode[pid] || 'primary');
      }
      return;
    }
    var head2 = section.querySelector('.rc-sec-head');
    if (head2) head2.style.display = '';
    var byCell = {};
    var maxShare = 0;
    z.cells.forEach(function(c) {
      byCell[c.depth + '|' + c.direction] = c;
      var share = (c.targets || 0) / classified;
      if (share > maxShare) maxShare = share;
    });
    var depths = [['deep', 'Deep'], ['intermediate', 'Intermediate'],
                  ['short', 'Short'], ['behind', 'Behind the line']];
    var dirs = ['left', 'middle', 'right'];
    var html = '<div class="rc-zmap"><div></div>' +
      dirs.map(function(dir) {
        return '<div class="rc-zmap-h">' + dir + '</div>';
      }).join('');
    depths.forEach(function(pair) {
      html += '<div class="rc-zmap-r">' + pair[1] + '</div>';
      dirs.forEach(function(dir) {
        var c = byCell[pair[0] + '|' + dir] || { targets: 0, yards: 0 };
        var style = '';
        if (c.targets > 0 && maxShare > 0) {
          var rel = (c.targets / classified) / maxShare;
          var alpha = (0.10 + 0.85 * rel).toFixed(2);
          style = ' style="background:rgba(18,45,75,' + alpha + ');' +
                  (rel > 0.55 ? 'color:#fff;' : '') + '"';
        }
        html += '<div class="rc-zmap-c"' + style + '>' +
          '<div class="rc-zmap-t">' + c.targets + '</div>' +
          '<div class="rc-zmap-y">' + c.yards + ' yds</div></div>';
      });
    });
    html += '</div>' +
      '<p class="rc-zmap-cap">Targets by depth and direction, ' + z.season +
      ' - from ' + z.games_covered + ' of ' + z.games_played + ' games</p>';
    host.innerHTML = html;
    section.style.display = '';
  }

  function rkRcRenderMetrics(r, d) {
    var host = document.getElementById('rkRcMetrics');
    var section = document.getElementById('rkRcMetricsSection');
    if (!host) return;
    var rows = ((d && d.advanced) || []).filter(function(a) {
      return a && a.raw != null && !a.component;
    });
    var byGroup = RK_RC_GROUPS.map(function() { return []; });
    rows.forEach(function(a) {
      var gi = 2;  // unmapped rows fall to Context
      RK_RC_GROUPS.forEach(function(g, i) {
        if (g.keys.indexOf(a.label) >= 0) gi = i;
      });
      byGroup[gi].push(a);
    });
    // Self-derived entries (PBP rushing reads + team context) ride
    // this same list: same grouped rows, no percentile bar.
    ((d && d.derived_metrics) || []).forEach(function(e) {
      if (!e || !e.label || e.value == null || e.value === '') return;
      var row = { label: e.label, raw: e.value,
                  detail: e.detail || null, percentile: null };
      var gi = 2;  // unmapped rows fall to Context
      RK_RC_GROUPS.forEach(function(g, i) {
        if (g.keys.indexOf(row.label) >= 0) gi = i;
      });
      byGroup[gi].push(row);
    });
    // Competition row: conference as the value, the component
    // percentile as its bar. Both already ride the detail payload.
    var conf = rkRcConference(d);
    if (conf) {
      var cp = rkDisplayPercentiles(r, d).competition;
      byGroup[2].push({ label: 'Competition', raw: conf,
                        percentile: cp != null ? cp : null });
    }
    var html = '';
    RK_RC_GROUPS.forEach(function(g, i) {
      if (!byGroup[i].length) return;
      html += '<div class="rc-group"><div class="rc-group-label">' + g.label +
        '</div><div class="rc-group-rows">' +
        byGroup[i].map(rkRcMetricRow).join('') + '</div></div>';
    });
    // Provenance for the derived rows, stated once here instead of
    // stacked under every row: each derived detail carries its
    // season, and the line names the season (or seasons) in play.
    var prov = document.getElementById('rkRcMetricsProv');
    if (prov) {
      var years = {};
      ((d && d.derived_metrics) || []).forEach(function(e) {
        var ym = e && e.detail ? /(\\d{4})/.exec(String(e.detail)) : null;
        if (ym) years[ym[1]] = true;
      });
      var ylist = Object.keys(years).sort();
      if (ylist.length === 1) {
        prov.textContent = 'Play-by-play rows from the ' + ylist[0] + ' season.';
        prov.style.display = '';
      } else if (ylist.length > 1) {
        prov.textContent = 'Play-by-play rows from the ' +
          ylist.slice(0, -1).join(', ') + ' and ' + ylist[ylist.length - 1] +
          ' seasons.';
        prov.style.display = '';
      } else {
        prov.textContent = '';
        prov.style.display = 'none';
      }
    }
    host.innerHTML = html;
    if (section) section.style.display = html ? '' : 'none';
  }

  // Scouting Notes: the model's stored key_reasons, numbered. The
  // projected-pick bullet is excluded (the pick lives in the header
  // meta and Class Standing now); capped at five. Notes render
  // identically before and after the detail bundle loads: the old
  // prose guard that deleted every "target" line when a season's
  // stored targets were impossible is gone (2026-12-01 audit) - it
  // also deleted the "Big target" portrait line, and the builder
  // already refuses to build notes from such seasons.
  function rkRcRenderNotes(r, d) {
    var host = document.getElementById('rkRcNotes');
    var section = document.getElementById('rkRcNotesSection');
    if (!host) return;
    var src = (d && d.key_reasons) || r.key_reasons || '';
    var lines = String(src).split('\\n')
      .map(function(l) { return l.trim().replace(/^[·\\-•*]\\s*/, ''); })
      .filter(function(l) { return l && !/projected pick/i.test(l); })
      .slice(0, 5);
    if (!lines.length) {
      host.innerHTML = '';
      if (section) section.style.display = 'none';
      return;
    }
    host.innerHTML = lines.map(function(l, i) {
      return '<li><span class="rc-n">' + (i + 1) + '</span><span>' +
        rkEsc(l) + '</span></li>';
    }).join('');
    if (section) section.style.display = '';
  }
</script>
""" + """
<script>
  function rkOpenModal(r) {
    var modal   = document.getElementById('rkModal');
    var content = document.getElementById('rkModalContent');
    var pid  = r.player_id || '';
    var name = r.name || 'Unknown';
    var pos  = (r.position || '').toUpperCase();
    var on = !!rkWatch[pid];
    var np = rkRcNameParts(name);

    // Header meta line: position (sky) | school | class year.
    var metaParts = [];
    if (pos) metaParts.push('<span class="rc-pos">' + rkEsc(pos) + '</span>');
    if (r.school) metaParts.push('<span>' + rkEsc(r.school) + '</span>');
    if (r.draft_class_year) metaParts.push('<span>' + r.draft_class_year + ' Class</span>');
    var metaHtml = metaParts.join('<span class="rc-sep">|</span>');

    // Vitals line: age, height, weight (present values only).
    var vitals = [];
    var ageNum = parseFloat(r.age);
    if (r.age != null && !isNaN(ageNum)) vitals.push('<b>' + ageNum.toFixed(1) + ' yrs</b>');
    var ht = rkHeightStr(r);
    if (ht) vitals.push(rkEsc(ht));
    var wt = rkWeightStr(r);
    if (wt) vitals.push(rkEsc(wt));

    var grade = rkRcGradeOf(r, null);

    // Hero/mini photo: the rankings payload already carries the ESPN
    // college headshot (espnHeadshot/headshot_url); initials are only
    // the fallback for prospects with no photo or a dead URL.
    var hsUrl = r.espnHeadshot || r.headshot_url || '';
    var heroTile = hsUrl
      ? '<img class="rc-headshot" src="' + rkEsc(hsUrl) + '" alt="" loading="lazy" data-fb-name="' + rkEsc(name) + '" data-fb-school="' + rkEsc(r.school || '') + '" onerror="rkRcImgFallback(this)">'
      : '<div class="rc-initials"><b>' + rkEsc(rkRcInitials(name)) + '</b>' +
          (r.school ? '<span>' + rkEsc(r.school) + '</span>' : '') + '</div>';
    var miniTile = hsUrl
      ? '<img class="rc-mini-headshot" src="' + rkEsc(hsUrl) + '" alt="" loading="lazy" data-fb-mini="1" data-fb-name="' + rkEsc(name) + '" onerror="rkRcImgFallback(this)">'
      : '<span class="rc-mini-initials">' + rkEsc(rkRcInitials(name)) + '</span>';

    content.innerHTML =
      '<div class="rc-actions">' +
        (r.archive ? '' :
          '<button class="rc-cmp-btn" data-rk-compare="1">Compare</button>') +
        '<button class="player-modal-watchlist-btn rk-star rc-icon-btn' +
          (on ? ' watching player-modal-watchlist-btn--active' : '') +
          '" data-rk-star="1" title="' + (on ? 'Remove from watchlist' : 'Add to watchlist') +
          '" aria-pressed="' + (on ? 'true' : 'false') + '" aria-label="Watch ' +
          rkEsc(name) + '"><span class="wl-star-glyph" aria-hidden="true">☆</span></button>' +
        '<button class="rc-icon-btn" onclick="rkCloseModal()" aria-label="Close">×</button>' +
      '</div>' +
      '<div class="rc-mini" id="rkRcMini" aria-hidden="true">' +
        miniTile +
        '<span class="rc-mini-name">' + rkEsc(name) + '</span>' +
        '<span class="rc-mini-grade"><span class="rc-mini-num" id="rkRcMiniGrade">-</span></span>' +
        '<button class="rc-mini-close" onclick="rkCloseModal()" aria-label="Close">×</button>' +
      '</div>' +
      '<div class="rc-headwrap">' +
      '<div class="rc-hero">' +
        '<div class="rc-hero-left">' +
          heroTile +
          '<div class="rc-nameblock">' +
            '<div class="rc-name">' + rkEsc(name) + '</div>' +
            '<div class="rc-meta1">' + metaHtml + '</div>' +
            (vitals.length
              ? '<div class="rc-vitals">' + vitals.join(' &nbsp;|&nbsp; ') + '</div>'
              : '') +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="rc-topbar">' +
        '<div class="rc-bar-cell rc-bar-grade">' +
          '<div class="rc-grade-label">Prospect Grade</div>' +
          '<div class="rc-grade-num" id="rkRcGrade">' +
            (grade == null ? '-' : grade.toFixed(1)) + '</div>' +
          '<div class="rc-grade-context" id="rkRcContext"></div>' +
        '</div>' +
        '<section class="rc-arch" id="rkRcArch" style="display:none"></section>' +
      '</div>' +
      '</div>' +
      '<div class="rc-body">' +
        '<aside class="rc-rail">' +
          '<section class="rc-section rc-comps-section">' +
            '<div class="rc-sec-head rc-comps-head"><h3>Comparable Players</h3></div>' +
            '<p class="rc-subline rc-comps-sub">Historical comps from the BR Fantasy database</p>' +
            '<div id="rkRcComps">' + rkLoadingHtml() + '</div>' +
          '</section>' +
          '<div class="rc-panel" id="rkRcStanding" style="display:none"></div>' +
        '</aside>' +
        '<div class="rc-main">' +
          '<section class="rc-section rc-sec-grade" id="rkRcGradeSection" style="display:none">' +
            '<div class="rc-sec-head"><h3>Grade Breakdown</h3>' +
              '<span class="rc-side" id="rkRcGradeSide"></span></div>' +
            '<div class="rc-grade-conf" id="rkRcConf" style="display:none"></div>' +
            '<div id="rkRcGradeBreakdown"></div>' +
          '</section>' +
          '<section class="rc-section rc-sec-notes" id="rkRcNotesSection">' +
            '<div class="rc-sec-head"><h3>Scouting Notes</h3></div>' +
            '<ul class="rc-notes" id="rkRcNotes"></ul>' +
          '</section>' +
          '<section class="rc-section rc-sec-prod">' +
            '<div class="rc-sec-head"><h3>Production by Year</h3>' +
              '<span class="rc-trend" id="rkRcTrend" style="display:none"></span></div>' +
            '<div id="rkRcChart">' + rkLoadingHtml() + '</div>' +
          '</section>' +
          '<section class="rc-section rc-sec-season">' +
            '<div class="rc-sec-head"><h3>Season Lines</h3></div>' +
            '<div id="rkRcSeasonTable">' + rkLoadingHtml() + '</div>' +
          '</section>' +
          '<section class="rc-section rc-sec-gamelog" id="rkRcGameLogSection" style="display:none">' +
            '<button type="button" class="rc-gamelog-toggle" data-rk-gamelog-toggle aria-expanded="false" aria-controls="rkRcGameLogBody">' +
              '<span class="rc-gamelog-title">Game Log</span>' +
              '<span class="rc-gamelog-meta" id="rkRcGameLogMeta"></span>' +
              '<span class="rc-gamelog-chev" aria-hidden="true">&rsaquo;</span>' +
            '</button>' +
            '<div class="rc-gamelog-body" id="rkRcGameLogBody" hidden>' +
              '<div id="rkRcGameLog"></div>' +
            '</div>' +
          '</section>' +
          '<section class="rc-section rc-sec-zones" id="rkRcTargetMapSection" style="display:none">' +
            '<div class="rc-sec-head"><h3>Target Map</h3></div>' +
            '<div id="rkRcTargetMap"></div>' +
          '</section>' +
          '<section class="rc-section rc-sec-metrics" id="rkRcMetricsSection">' +
            '<div class="rc-sec-head"><h3>Metric Breakdown</h3>' +
              '<span class="rc-side">Percentile</span></div>' +
            '<p class="rc-subline rc-metrics-prov" id="rkRcMetricsProv" style="display:none"></p>' +
            '<div class="rc-metric-head"><span>Metric</span><span class="r">Value</span>' +
              '<span></span><span class="r">Percentile</span></div>' +
            '<div id="rkRcMetrics">' + rkLoadingHtml() + '</div>' +
          '</section>' +
        '</div>' +
      '</div>' +
      '<footer class="rc-foot"><span class="rc-brand">BR Fantasy</span>' +
        '<p>BR Fantasy prospect report' +
          (rkPercentilePool ? ' &middot; ' + rkEsc(rkPercentilePool) : '') +
          ' &middot; Data: BR Fantasy / CFBD</p></footer>' +
      '<div id="rkCompareView" style="display:none"></div>';

    // Watchlist star (direct binding, no inline handler).
    var starBtn = content.querySelector('[data-rk-star]');
    if (starBtn) starBtn.addEventListener('click', function(ev) {
      rkToggleWatchModal(ev, pid, name);
    });
    // Game Log disclosure: collapsed by default (the body starts
    // hidden and the toggle at aria-expanded=false in the markup);
    // the modal content is rebuilt on every open, so the state
    // resets with it.
    var glToggle = content.querySelector('[data-rk-gamelog-toggle]');
    if (glToggle) glToggle.addEventListener('click', function() {
      var body = document.getElementById('rkRcGameLogBody');
      var open = glToggle.getAttribute('aria-expanded') === 'true';
      glToggle.setAttribute('aria-expanded', open ? 'false' : 'true');
      if (body) body.hidden = open;
    });
    // Compare entry: the left side is this prospect; any previous
    // pairing is cleared so each modal open starts a fresh compare.
    rkCmpState.left = { row: r, detail: null };
    rkCmpState.right = null;
    var cmpBtn = content.querySelector('[data-rk-compare]');
    if (cmpBtn) cmpBtn.addEventListener('click', function() { rkCmpOpen(); });
    rkRcFillContext(r, {});
    rkRcFillHeroNote(r, {});
    rkRcRenderArch(r, {});
    // In the combined (All) view the board row's ranks are combined
    // ranks, so the class-standing panel waits for the detail payload
    // (which carries class ranks) instead of mislabeling them.
    if (rkViewSel !== 'all') rkRcRenderStanding(r);
    rkRcRenderGrade(r, {});
    rkRcRenderNotes(r, {});
    // Archive rows carry no seasons, advanced metrics, or comps: the
    // sections that would render them are removed outright, never
    // shown as empty placeholders.
    if (r.archive) {
      ['.rc-sec-prod', '.rc-sec-season', '.rc-comps-section',
       '#rkRcMetricsSection'].forEach(function(sel) {
        var sec = content.querySelector(sel);
        if (sec) sec.style.display = 'none';
      });
    }
    content.scrollTop = 0;
    rkRcSetupMini();

    modal.style.display = 'flex';
    document.body.style.overflow = 'hidden';

    // Auto-link to Sleeper ID silently in background (stored
    // prospects only; archive ids have no Sleeper link to make).
    if (pid && !r.archive) {
      fetch('/api/prospects/auto-link/' + encodeURIComponent(pid)).catch(function(){});
    }

    // Detail bundle: season lines, advanced metrics, archetype,
    // percentiles, key reasons.
    var yearQ = r.draft_class_year || rkDraftYear || '';
    fetch('/api/prospects/player/' + encodeURIComponent(pid) + '?year=' + encodeURIComponent(yearQ))
      .then(function(res){ return res.json(); })
      .then(function(d) { rkFillDetail(r, d || {}); })
      .catch(function() {
        ['rkRcChart', 'rkRcSeasonTable', 'rkRcMetrics'].forEach(function(id) {
          var el = document.getElementById(id);
          if (el) el.innerHTML = '<span style="font-size:13px;color:var(--text-muted);">Details unavailable.</span>';
        });
      });

    // Historical comparables from real past draft classes; the
    // endpoint resolves archive prospects from their stored rows
    // too, so every class fetches.
    fetch('/api/prospects/comparables/' + encodeURIComponent(pid))
      .then(function(res){ return res.json(); })
      .then(function(cd) { rkRcRenderComps((cd && cd.comparables) || [], {
        production: r.production_score, efficiency: r.efficiency_score,
        breakout: r.breakout_profile_score, competition: r.competition_score,
        athleticism: r.athleticism_score, age: r.age_score,
        capital: r.projected_draft_capital_score }, !!r.archive); })
      .catch(function() {
        var cb = document.getElementById('rkRcComps');
        if (cb) cb.innerHTML = '<span style="font-size:13px;color:var(--text-muted);">Could not load comparables.</span>';
      });
  }

  function rkFillDetail(r, d) {
    rkRcFillContext(r, d);
    rkRcFillHeroNote(r, d);
    rkRcRenderArch(r, d);
    rkRcRenderGrade(r, d);
    rkRcRenderNotes(r, d);
    rkRcRenderChart(r, d);
    rkRcRenderSeasonTable(r, d);
    rkRcRenderGameLog(r, d);
    rkRcRenderTargetMap(r, d);
    rkRcRenderMetrics(r, d);
    if (rkViewSel === 'all') rkRcRenderClassStanding(r, d);
    // Keep an open compare in sync: whichever side holds this
    // player takes the detail bundle when it lands.
    ['left', 'right'].forEach(function(k) {
      var s = rkCmpState[k];
      if (s && s.row && s.row.player_id === r.player_id) s.detail = d;
    });
    rkCmpRender();
  }

  // Class Standing for the combined (All) view, rendered from the
  // detail payload because the board row's ranks there are combined
  // ranks. Only lines the payload can actually support are rendered:
  // archive details carry class sizes, stored details carry class
  // ranks; a line with no data behind it is omitted, never faked.
  function rkRcRenderClassStanding(r, d) {
    var host = document.getElementById('rkRcStanding');
    if (!host || !d) return;
    var pos = (r.position || '').toUpperCase();
    var cls = d.draft_class_year || r.draft_class_year || '';
    var rows = '';
    if (d.position_rank && d.position_class_size) {
      rows += '<div class="rc-kv"><span class="rc-k">Position</span><span class="rc-v">' +
        rkEsc(pos + d.position_rank) + ' of ' + d.position_class_size +
        (cls ? ' in the ' + cls + ' class' : '') + '</span></div>';
    }
    if (d.overall_rank != null && d.overall_rank !== '') {
      rows += '<div class="rc-kv"><span class="rc-k">Overall</span>' +
        '<span class="rc-v sky">#' + d.overall_rank + ' overall' +
        (d.class_size ? ' of ' + d.class_size : '') +
        (cls ? ' · ' + cls + ' class' : '') + '</span></div>';
    }
    var pick = d.actual_pick != null && d.actual_pick !== ''
      ? Math.round(parseFloat(d.actual_pick)) : null;
    if (pick != null && !isNaN(pick)) {
      rows += '<div class="rc-kv"><span class="rc-k">Draft pick</span><span class="rc-v">' +
        'Pick ' + pick + ' &middot; Round ' + Math.ceil(pick / 32) + '</span></div>';
    }
    var note = '';
    if (d.archive) {
      note = '<p class="rc-panel-note">Graded with the current model' +
        (d.model_version ? ' (' + rkEsc(d.model_version) + ')' : '') +
        '. Not the board as it stood on draft day.</p>';
    }
    if (!rows && !note) { host.style.display = 'none'; host.innerHTML = ''; return; }
    host.innerHTML = '<h3 class="rc-panel-h">Class Standing</h3>' + rows + note;
    host.style.display = '';
  }

  // Sticky mini-header: observe the hero inside the modal's own
  // scroll container; the bar slides in once the hero leaves the
  // scroll viewport and back out when it returns.
  var rkMiniObserver = null;

  function rkRcSetupMini() {
    var content = document.getElementById('rkModalContent');
    var mini = document.getElementById('rkRcMini');
    var hero = content ? content.querySelector('.rc-hero') : null;
    if (rkMiniObserver) { rkMiniObserver.disconnect(); rkMiniObserver = null; }
    if (!content || !mini || !hero || !('IntersectionObserver' in window)) return;
    mini.classList.remove('is-visible');
    mini.setAttribute('aria-hidden', 'true');
    rkMiniObserver = new IntersectionObserver(function(entries) {
      var vis = !(entries.length && entries[0].isIntersecting);
      mini.classList.toggle('is-visible', vis);
      mini.setAttribute('aria-hidden', vis ? 'false' : 'true');
    }, { root: content, threshold: 0 });
    rkMiniObserver.observe(hero);
  }

  function rkCloseModal() {
    if (rkMiniObserver) { rkMiniObserver.disconnect(); rkMiniObserver = null; }
    document.getElementById('rkModal').style.display = 'none';
    document.body.style.overflow = '';
  }

  // Close on backdrop click
  document.getElementById('rkModal').addEventListener('click', function(e) {
    if (e.target === this) rkCloseModal();
  });

  // ── Load data ──────────────────────────────────────────────────────────────
  // The Class select (like Sort) joins the site's custom dropdown
  // (CSD). The app shell enhances selects on full loads and on
  // soft-nav roots; this explicit call covers the prospects root
  // itself, following the house pattern for page-owned selects.
  if (window.initCustomSelects) window.initCustomSelects(document.getElementById('prospectsCard'));

  (function() {
    var inp = document.getElementById('rookieSearch');
    var clr = document.getElementById('rookieSearchClear');
    inp.addEventListener('input', function() {
      rkSearch = inp.value.trim();
      clr.style.display = rkSearch.length > 0 ? 'block' : 'none';
      rkRender();
    });
  })();

  // Clickable column headers (native board pattern): click a column to
  // sort by it, click again to flip direction. Bound once; targets resolve
  // at event time so soft-nav re-renders keep working.
  if (!window.__rkSortBound) {
    window.__rkSortBound = true;
    (function() {
      function rkHeaderCell(e) {
        var cell = e.target && e.target.closest ? e.target.closest('#rkTableHeader [data-pr-sort-col]') : null;
        return cell || null;
      }
      function rkHeaderKey(cell) {
        var col = cell.getAttribute('data-pr-sort-col');
        if (col === 'player') return 'name';
        if (col === 'prod') return 'prod';
        if (col === 'eff') return 'eff';
        if (col === 'brk') return 'brk';
        return rkSortKey;
      }
      document.addEventListener('click', function(e) {
        var cell = rkHeaderCell(e);
        if (cell) rkHeaderSort(rkHeaderKey(cell));
      });
      document.addEventListener('keydown', function(e) {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        var cell = rkHeaderCell(e);
        if (!cell) return;
        e.preventDefault();
        rkHeaderSort(rkHeaderKey(cell));
      });
    })();
  }

  // Show the loading skeleton as the board's ONLY content: the rows,
  // header, count, and empty/error states of the previous board are
  // cleared in the same pass, so the skeleton can never stack on top
  // of rendered rows while a fetch is in flight.
  function rkShowLoading() {
    var listEl = document.getElementById('rkList');
    if (listEl) listEl.innerHTML = '';
    var headEl = document.getElementById('rkTableHeader');
    if (headEl) headEl.style.display = 'none';
    var countEl = document.getElementById('rkCount');
    if (countEl) countEl.style.display = 'none';
    var emptyEl = document.getElementById('rkEmpty');
    if (emptyEl) emptyEl.style.display = 'none';
    var errEl = document.getElementById('rkError');
    if (errEl) errEl.style.display = 'none';
    var loadEl = document.getElementById('rkLoading');
    if (loadEl) loadEl.style.display = '';
  }

  // A failed fetch hides the skeleton without touching its markup;
  // the error line shows only when no board is painted (with SSR rows
  // on screen the board stays and the failure is silent, matching the
  // fail-soft server render).
  function rkLoadFailed() {
    var loadEl = document.getElementById('rkLoading');
    if (loadEl) loadEl.style.display = 'none';
    var hasRows = !!document.querySelector('#rkList .pr-player-row');
    var errEl = document.getElementById('rkError');
    if (errEl) errEl.style.display = hasRows ? 'none' : '';
  }

  fetch('/api/prospects/active-class')
    .then(function(r){ return r.json(); })
    .then(function(d) {
      rkDraftYear = d.draft_class_year || new Date().getFullYear();
      // Fetch draft status
      return fetch('/api/prospects/draft-status?year=' + rkDraftYear);
    })
    .then(function(r){ return r.json(); })
    .then(function(status) {
      rkDraftComplete = status.draft_complete || false;
      rkViewSel = String(rkDraftYear);
      return fetch('/api/prospects/rankings?year=' + rkDraftYear);
    })
    .then(function(r){ return r.json(); })
    .then(function(data) { rkApplyBoard(data); })
    .catch(function(err) {
      console.error('[rookies] Load error:', err);
      rkLoadFailed();
    });

  // Apply one rankings payload to the board: the initial active-class
  // load and every Class-selector switch share this path, so filters,
  // sort, count, and tags behave identically per class.
  function rkApplyBoard(data) {
    document.getElementById('rkLoading').style.display = 'none';
    var rkErrEl = document.getElementById('rkError');
    if (rkErrEl) rkErrEl.style.display = 'none';
    rkAllPlayers = data.rankings || [];
    rkPercentilePool = data.percentile_pool || '';
    rkLoaded = true;
    rkPipelinePaused = !!data.paused;
    rkIsArchiveView = !!data.archive;
    rkShowYearMeta = rkIsArchiveView;
    // Subtitle slot: the class on show + the pool line generated
    // server-side from the reference population actually used for
    // the percentiles.
    var poolEl = document.getElementById('rkPoolLine');
    if (poolEl && data.percentile_pool) {
      var clsLabel = rkViewSel === 'all' ? 'All draft classes' :
        (rkViewSel || rkDraftYear) + ' draft class';
      poolEl.textContent = clsLabel + '. ' + data.percentile_pool + '.';
    }
    // Past-class honesty line: archive boards are graded with the
    // current model, not the board as it stood on draft day.
    var noteEl = document.getElementById('rkArchiveNote');
    if (noteEl) noteEl.style.display = rkIsArchiveView ? '' : 'none';
    var pausedBanner = document.getElementById('rkPausedBanner');
    if (pausedBanner) {
      if (rkPipelinePaused && rkAllPlayers.length) {
        pausedBanner.style.display = '';
        var asOf = document.getElementById('rkPausedAsOf');
        if (asOf && data.last_updated) asOf.textContent = '(as of ' + data.last_updated + ')';
      } else {
        pausedBanner.style.display = 'none';
      }
    }
    rkRender();
  }

  // Class selector: fetch the chosen class (or the combined board)
  // and re-render through the same path as the initial load.
  function rkSetClass(sel) {
    rkViewSel = String(sel);
    rkLoaded = false;
    rkShowLoading();
    fetch('/api/prospects/rankings?year=' + encodeURIComponent(rkViewSel))
      .then(function(r){ return r.json(); })
      .then(function(data) { rkApplyBoard(data); })
      .catch(function(err) {
        console.error('[rookies] Class load error:', err);
        rkLoadFailed();
      });
  }

  // Targeted refresh: reload the board for the class on screen
  // through the same path as the class selector. Position filters,
  // search and sort are globals rkRender re-applies, so they are
  // preserved. Settles when the board reports loaded; the board's
  // error state rejects.
  window.brPageRefresh = function() {
    var list = document.getElementById('rkList');
    if (!list || list.isConnected === false) {
      delete window.brPageRefresh;
      return Promise.resolve();
    }
    rkSetClass(rkViewSel);
    return new Promise(function(resolve, reject) {
      var started = Date.now();
      var iv = setInterval(function() {
        var err = document.getElementById('rkError');
        if (err && err.style.display !== 'none' && err.textContent.trim()) {
          clearInterval(iv); reject(new Error('prospects load failed')); return;
        }
        if (rkLoaded) { clearInterval(iv); resolve(); return; }
        // rkLoadFailed with rows already on the board keeps those rows
        // and hides both states: that is the loader's own settled
        // failure mode, not a hang.
        var loadEl = document.getElementById('rkLoading');
        if (Date.now() - started > 800 && loadEl && loadEl.style.display === 'none' &&
            document.querySelector('#rkList .pr-player-row')) {
          clearInterval(iv); resolve(); return;
        }
        if (Date.now() - started > 20000) {
          clearInterval(iv); reject(new Error('prospects load timed out'));
        }
      }, 120);
    });
  };
</script>
"""
    body = body.replace("<!--RK_CLASS_OPTIONS-->", _rk_class_options())
    return _inject_ssr_rows(body)
