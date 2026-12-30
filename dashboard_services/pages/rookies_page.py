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
_RK_PCT_CELLS = (("production", "pr-prod"), ("efficiency", "pr-eff"),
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


def _rk_pick_str(p) -> str | None:
    """An average pick as a draft position (14.5 -> '2.03'): round
    and slot on a 12-team board. None for an absent/invalid pick."""
    try:
        n = float(p) if p not in (None, "") else float("nan")
    except (TypeError, ValueError):
        return None
    if n != n or n <= 0:
        return None
    rnd = int((n - 1) // 12) + 1
    # JS Math.round semantics (half up), matching the client's
    # rkMktPickStr — Python's round() would banker's-round .5 down.
    import math
    slot = int(math.floor(n - (rnd - 1) * 12 + 0.5))
    if slot > 12:
        rnd += 1
        slot -= 12
    if slot < 1:
        slot = 1
    return f"{rnd}.{slot:02d}"


def _rk_pair_cell(sf_txt, qb_txt, extra_cls: str) -> str:
    """One stacked SF-over-1QB pair cell (the board's Value and ADP
    columns), mirroring the client's rkPairCell markup. A missing
    fact is a muted dash so the column rhythm holds."""
    def _row(fmt, txt):
        if txt is None:
            return (f'<span class="rk-pair-row"><span class="rk-pair-fmt">{fmt}</span>'
                    f'<span class="rk-pair-num dash">&ndash;</span></span>')
        return (f'<span class="rk-pair-row"><span class="rk-pair-fmt">{fmt}</span>'
                f'<span class="rk-pair-num">{_rk_esc(txt)}</span></span>')
    return (f'<span class="rk-pair {extra_cls}">'
            f'{_row("SF", sf_txt)}{_row("1QB", qb_txt)}</span>')


def _rk_value_pair_cell(row: dict) -> str:
    """The Value pair: real dynasty values only — a row that fails
    the has-value test (rookie_api._market_facts) renders dashes,
    never the grade translation."""
    if not row.get("has_value"):
        return _rk_pair_cell(None, None, "pr-val")

    def _fmt(v):
        try:
            f = float(v) if v not in (None, "") else float("nan")
        except (TypeError, ValueError):
            return None
        return None if f != f else str(int(round(f)))
    return _rk_pair_cell(_fmt(row.get("sf_value")), _fmt(row.get("value")),
                         "pr-val")


def _rk_adp_pair_cell(row: dict) -> str:
    """The ADP pair from the row's avg_pick (1QB) / sf_avg_pick."""
    return _rk_pair_cell(_rk_pick_str(row.get("sf_avg_pick")),
                         _rk_pick_str(row.get("avg_pick")), "pr-adp")


def _rk_board_row_html(r: dict, show_value: bool = True,
                       show_adp: bool = True) -> str:
    """One board row, mirroring the client's rkBoardRow markup.

    The watchlist star is the only client-only piece (it reads
    localStorage); the client render adds it back on load.

    show_value / show_adp are the class-level market gates (the same
    facts _prospects_ssr caches as "mkt"): when a class has no real
    value (or no ADP) anywhere, the pair cell is not rendered at all
    instead of a column of dashes nobody can act on. A class with
    data keeps the cells, dashes included for rows without a fact.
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
    if show_value:
        cells += _rk_value_pair_cell(r)
    if show_adp:
        cells += _rk_adp_pair_cell(r)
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
    the featured top rows in the default board order (rookie_api's
    _board_default_sort_key: has-value players by value, then grade
    order), band dividers where the band changes. An unflagged row
    counts as featured, matching the client, so a flagless payload
    renders the full board exactly as before.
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
        # Market-column gates for the first paint, mirroring the
        # client's rkBoardHasValue / rkBoardHasAdp over the full
        # class (not just the featured top rows): a class with no
        # real value or no ADP anywhere starts with that column
        # already hidden instead of flashing a column of dashes.
        def _num(v):
            try:
                f = float(v) if v not in (None, "") else float("nan")
            except (TypeError, ValueError):
                return None
            return None if f != f else f
        has_val = any(r.get("has_value") and
                      (_num(r.get("sf_value")) is not None or
                       _num(r.get("value")) is not None) for r in rows)
        has_adp = any(_rk_pick_str(r.get("sf_avg_pick")) is not None or
                      _rk_pick_str(r.get("avg_pick")) is not None
                      for r in rows)
        _ssr_cache["mkt"] = (has_val, has_adp)

        def _rank_key(r):
            v = r.get("overall_rank")
            if v in (None, ""):
                return (1, 0.0)
            try:
                return (0, float(v))
            except (TypeError, ValueError):
                return (1, 0.0)

        try:
            from dashboard_services.rookie_api import (
                _board_default_sort_key as _order_key)
        except Exception:
            _order_key = _rank_key

        parts, last_band = [], None
        items = []
        for r in sorted(visible, key=_order_key)[:_SSR_LIMIT]:
            band = (r.get("tag") or {}).get("band")
            if band and band != last_band:
                parts.append(_rk_band_divider_html(band))
                last_band = band
            parts.append(_rk_board_row_html(
                r, show_value=has_val, show_adp=has_adp))
            items.append(r)
        _ssr_cache["items"] = items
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
    has_val, has_adp = _ssr_cache.get("mkt", (True, True))
    if not has_val or not has_adp:
        extra = ("" if has_val else " rk-no-value") + \
                ("" if has_adp else " rk-no-adp")
        body = body.replace(
            '<div class="card central" id="prospectsCard">',
            f'<div class="card central{extra}" id="prospectsCard">', 1)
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


def prospects_itemlist_jsonld() -> str:
    """ItemList structured data for the server-rendered top rows.

    Built from the exact rows _prospects_ssr rendered (same featured
    pool, same board order), so the structured data can never drift
    from the visible board. Lives in a <script> tag in the body, the
    pattern the dynasty value chart and the FAQ page already use, so
    it never leaks into visible text. "" when no board rendered.
    """
    _prospects_ssr()
    items = _ssr_cache.get("items") or []
    if not items:
        return ""
    import json as _json
    elements = []
    for i, r in enumerate(items, start=1):
        name = str(r.get("name") or "Unknown")
        pos = str(r.get("position") or "").upper()
        school = str(r.get("school") or "")
        desc_bits = [b for b in (pos, school) if b]
        item = {"@type": "Thing", "name": name}
        if desc_bits:
            item["description"] = " · ".join(desc_bits)
        elements.append({"@type": "ListItem", "position": i, "item": item})
    ld = {
        "@context": "https://schema.org",
        "@type": "ItemList",
        "name": "NFL Draft Prospect Rankings",
        "itemListElement": elements,
    }
    return (
        '<script type="application/ld+json">'
        + _json.dumps(ld, separators=(",", ":")).replace("<", "\\u003c")
        + "</script>"
    )


# Grade bands in the settled language (rookie_api.prospect_tag):
# Elite 94+, Great 90-93.9, Good 80-89.9, Average 70-79.9, Day 3 under 70.
_PROSPECT_BAND_LINES = (
    ("Elite", "94 and up"),
    ("Great", "90 to 93.9"),
    ("Good", "80 to 89.9"),
    ("Average", "70 to 79.9"),
    ("Day 3", "under 70"),
)


def prospects_seo_section(class_year) -> str:
    """Crawlable explainer under the board: how the order and the
    grades work, in the page's own card grammar. Server-rendered so a
    guest (and a crawler) gets the method, not just rows. Copy rules:
    no em dashes, bands exactly as prospect_tag defines them, and the
    ordering rule as settled: grade first until a player carries a
    real dynasty value, then value with the grade alongside.

    Expanded 2026-12-24 (AdSense content depth): the original section
    ran under 200 words, so the page read as a bare numbers table.
    This version carries the full method: what the grade is (a pure
    talent grade and a future outlook, not a college production
    ranking and not a draft prediction), the legs that build it, why
    a suppressed early season does not cap it, and an FAQ.
    """
    band_items = "".join(
        f'<li><strong>{label}:</strong> {span}</li>'
        for label, span in _PROSPECT_BAND_LINES
    )
    return (
        '<section class="card central" id="prospectsAbout" '
        'style="max-width:1180px;margin-top:14px;">'
        f'<h2 style="margin:0 0 8px;">How the {class_year} prospect '
        'rankings work</h2>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0 0 10px;">'
        'Every prospect is graded on production, efficiency and breakout '
        'evidence from his college career, scored against drafted players '
        'at his position. The board is ordered by grade. Once a player '
        'carries a real dynasty trade value, the board orders by that '
        'value instead, with the grade still shown alongside it. The '
        f'{class_year} class has no real dynasty values yet, so this '
        'board is in grade order from top to bottom.</p>'
        '<h3 style="margin:14px 0 6px;">What the grade measures</h3>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0 0 10px;">'
        'The grade is a future outlook, not a ranking of college careers '
        'and not a prediction of draft position. It carries no draft '
        'capital weight at all: where the NFL is expected to take a '
        'player never raises or lowers his number here, so the grade '
        'grades the player, not the league\'s opinion of him. Each '
        'performance leg is read as a percentile against the drafted '
        'players who came before him at his position, so a grade in the '
        '90s means his college profile sits with the prospects who '
        'became real NFL producers, not merely that he was productive '
        'in school.</p>'
        '<h3 style="margin:14px 0 6px;">Why a quiet early season does not cap a grade</h3>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0 0 10px;">'
        'A prospect who spent his first seasons behind older starters, '
        'in a loaded position room, hurt, or in a suppressed offense is '
        'not graded as if those seasons were his ceiling. The model '
        'rewards the peak and the per-game evidence a player did post, '
        'so spiky excellence counts for more than steady volume at a '
        'lower level. The reverse is priced too: a long career of '
        'ordinary efficiency does not climb just because the totals are '
        'big. Read the percentiles on any prospect\'s report to see '
        'which legs carry his grade and which ones are still a question.</p>'
        '<div style="font-weight:700;margin:12px 0 6px;">Grade bands</div>'
        f'<ul style="color:var(--text-muted);line-height:1.8;'
        f'margin:0 0 10px;padding-left:20px;">{band_items}</ul>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0 0 10px;">'
        'The bands are a reading scale, not buckets: no quota fills any '
        'band, and a 99 is reachable at every position through the '
        'model\'s own legs, which is why almost nobody gets there. '
        'Open any prospect for his full report: season lines, metric '
        'breakdown, comparable players and scouting notes. His archetype '
        'evidence prints as one plain line, each fact separated by a '
        'middot, so the case for the grade is readable at a glance.</p>'
        '<h3 style="margin:14px 0 6px;">Prospect grades FAQ</h3>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0 0 10px;">'
        '<strong>Is the grade where he will be drafted?</strong><br>'
        'No. Draft capital is deliberately left out of the grade. A '
        'player the NFL takes late can grade above one it takes early '
        'when his college profile is stronger, and the board will say '
        'so.</p>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0 0 10px;">'
        '<strong>Why do two players at the same position grade so far apart?</strong><br>'
        'Because the legs are percentiles, not totals. Efficiency and '
        'peak production separate prospects whose raw counting stats '
        'look similar, especially across different team contexts and '
        'career lengths.</p>'
        '<p style="color:var(--text-muted);line-height:1.7;margin:0;">'
        '<strong>When do grades turn into dynasty values?</strong><br>'
        'After the draft, when landing spots and real market prices '
        'exist. From then on the board orders by value with the grade '
        'alongside it, so you can see where the market and the model '
        'agree and where they split.</p>'
        '<p style="line-height:1.7;margin:12px 0 0;">'
        'Next steps: <a href="/rankings/dynasty">dynasty rankings</a>, '
        'the <a href="/trade">trade calculator</a>, and the '
        '<a href="/guides">strategy guides</a>.</p>'
        '</section>'
    )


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
      <h1 id="rookiesTitle" class="page-head-title">Rookie Prospects</h1>
      <p class="page-head-sub" id="rkClassLine"><!--RK_CLASS_YEAR--> class</p>
      <div id="rkPausedBanner" style="display:none;margin-top:10px;padding:8px 12px;border-radius:8px;
           border:1px solid color-mix(in srgb,#b45309 35%,var(--border));background:color-mix(in srgb,#b45309 12%,transparent);
           font-size:13px;color:var(--text);">
        Prospect rankings are paused until the next draft cycle. Showing the last published board
        <span id="rkPausedAsOf"></span>.
      </div>
    </div>
  </div>

  <!-- View switch: Players board | Class strength -->
  <div class="cs-viewbar">
    <div class="cs-seg" id="csViewSeg">
      <button type="button" data-csview="players" class="on" onclick="csSetView('players')">Players</button>
      <button type="button" data-csview="class" onclick="csSetView('class')">Class strength</button>
    </div>
  </div>

  <!-- Rankings panel -->
  <div id="rk-panel-rankings" class="card-body" style="padding-top:0;">

    <!-- Controls: compact stack, the Player Rankings template
         (Kaedon, 2026-12-16): a shorter search, ONE chip row carrying
         the position chips and a single Sort chip, then one slim
         line for the class selector and the Featured / All toggle.
         There is NO All position chip: no chip selected means every
         position shows, and tapping the active chip again clears it,
         exactly as Rankings. -->
    <div class="filter-controls-container">
      <!-- Row 1: Search -->
      <div class="filter-row filter-row-primary">
        <div class="filter-search">
          <input id="rookieSearch" type="text" placeholder="Search prospects…" autocomplete="off">
          <span class="mag"><i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i></span>
          <button id="rookieSearchClear" onclick="rkClearSearch()" aria-label="Clear search"
            style="display:none;position:absolute;right:8px;top:50%;transform:translateY(-50%);
                   background:none;border:none;cursor:pointer;color:var(--text-muted);
                   font-size:15px;padding:2px;">&#x2715;</button>
        </div>
      </div>

      <!-- Row 2: one unified chip row: position chips, a divider, and
           a single Sort chip whose menu carries every sort the old
           select offered. -->
      <div class="filter-row filter-row-secondary rk-chip-row">
        <div class="otc-day-filters filter-positions" role="group" aria-label="Filter by position">
          <button type="button" class="otc-day-filter pos-pill" data-pos="QB" aria-pressed="false" onclick="rkTogglePos('QB')">QB</button>
          <button type="button" class="otc-day-filter pos-pill" data-pos="RB" aria-pressed="false" onclick="rkTogglePos('RB')">RB</button>
          <button type="button" class="otc-day-filter pos-pill" data-pos="WR" aria-pressed="false" onclick="rkTogglePos('WR')">WR</button>
          <button type="button" class="otc-day-filter pos-pill" data-pos="TE" aria-pressed="false" onclick="rkTogglePos('TE')">TE</button>
        </div>
        <span class="rk-vdiv" aria-hidden="true"></span>
        <button type="button" class="rk-sort-chip" id="rkSortChip" aria-haspopup="true" aria-expanded="false" onclick="rkToggleSortMenu()">Sort: <span id="rkSortChipLabel">Rank</span> <span class="rk-sort-caret" aria-hidden="true">&#x25BE;</span></button>
        <div id="rkSortMenu" class="rk-sort-menu" style="display:none;" role="menu" aria-label="Sort by">
          <button type="button" class="rk-sort-opt active" data-sortkey="rank" role="menuitemradio" aria-checked="true" onclick="rkPickSort('rank')">Rank</button>
          <button type="button" class="rk-sort-opt" data-sortkey="val_sf" role="menuitemradio" aria-checked="false" onclick="rkPickSort('val_sf')">Value (SF)</button>
          <button type="button" class="rk-sort-opt" data-sortkey="val_1qb" role="menuitemradio" aria-checked="false" onclick="rkPickSort('val_1qb')">Value (1QB)</button>
          <button type="button" class="rk-sort-opt" data-sortkey="adp_sf" role="menuitemradio" aria-checked="false" onclick="rkPickSort('adp_sf')">ADP (SF)</button>
          <button type="button" class="rk-sort-opt" data-sortkey="adp_1qb" role="menuitemradio" aria-checked="false" onclick="rkPickSort('adp_1qb')">ADP (1QB)</button>
          <button type="button" class="rk-sort-opt" data-sortkey="grade" role="menuitemradio" aria-checked="false" onclick="rkPickSort('grade')">Grade</button>
          <button type="button" class="rk-sort-opt" data-sortkey="prod" role="menuitemradio" aria-checked="false" onclick="rkPickSort('prod')">Production %</button>
          <button type="button" class="rk-sort-opt" data-sortkey="eff" role="menuitemradio" aria-checked="false" onclick="rkPickSort('eff')">Efficiency %</button>
          <button type="button" class="rk-sort-opt" data-sortkey="brk" role="menuitemradio" aria-checked="false" onclick="rkPickSort('brk')">Breakout %</button>
          <button type="button" class="rk-sort-opt" data-sortkey="name" role="menuitemradio" aria-checked="false" onclick="rkPickSort('name')">Name</button>
        </div>
        <!-- Hidden sort select: kept as the sync target for the Sort
             chip, the column-header clicks, and the market-column
             pruning in rkSyncMarketColumns. -->
        <div class="filter-sort" style="display:none;">
          <label class="filter-label" for="rkSort">Sort</label>
          <select id="rkSort" onchange="rkSetSortKey(this.value)">
            <option value="rank">Rank</option>
            <option value="val_sf">Value (SF)</option>
            <option value="val_1qb">Value (1QB)</option>
            <option value="adp_sf">ADP (SF)</option>
            <option value="adp_1qb">ADP (1QB)</option>
            <option value="grade">Grade</option>
            <option value="prod">Production %</option>
            <option value="eff">Efficiency %</option>
            <option value="brk">Breakout %</option>
            <option value="name">Name</option>
          </select>
        </div>
      </div>

      <!-- Slim line: class selector and the Featured / All toggle as
           small muted text controls, no boxes (the Rankings utility
           line treatment). -->
      <div class="rk-slim-line">
        <span class="rk-slim-class filter-sort">
          <label class="filter-label" for="rkClass">Class:</label>
          <select id="rkClass" onchange="rkSetClass(this.value)"><!--RK_CLASS_OPTIONS--></select>
        </span>
        <span class="rk-slim-views" role="group" aria-label="Board view">
          <button type="button" class="rk-slim-toggle view-pill active" data-view="featured" aria-pressed="true" onclick="rkSetView('featured')">Featured</button>
          <span class="rk-slim-dot" aria-hidden="true">&middot;</span>
          <button type="button" class="rk-slim-toggle view-pill" data-view="all" aria-pressed="false" onclick="rkSetView('all')">All prospects</button>
        </span>
      </div>
    </div>

    <!-- Past-class note: archive views only (shown by rkApplyBoard) -->
    <div id="rkArchiveNote" style="display:none;font-size:12px;color:var(--text-muted);margin:0 0 10px;">
      Past classes graded with the current model. Not the board as it stood on draft day.
    </div>

    <!-- Count + Export: one line, the Rankings count-row pattern.
         Export is small text with an inline SVG icon in currentColor
         (the old PNG glyph is solid black, invisible on the dark
         card). -->
    <div class="rk-count-row">
      <div id="rkCount" style="display:none;"></div>
      <button type="button" class="btn btn-ghost btn-sm rk-export-btn" onclick="rkExportCSV()" title="Export CSV" aria-label="Export CSV"><svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v11"/><path d="m7.5 10.5 4.5 4.5 4.5-4.5"/><path d="M4 19h16"/></svg> Export</button>
    </div>

    <!-- Column header (native board grammar; shown by rkRender) -->
    <div id="rkTableHeader" class="pr-grid-row" style="display:none">
      <span>#</span>
      <span data-pr-sort-col="player">Player</span>
      <span class="th-r" id="rkProdHeader" data-pr-sort-col="prod">Prod</span>
      <span class="th-r" id="rkEffHeader" data-pr-sort-col="eff">Eff</span>
      <span class="th-r" id="rkBrkHeader" data-pr-sort-col="brk">Brk</span>
      <span class="th-r" id="rkValHeader" data-pr-sort-col="val_sf">Value</span>
      <span class="th-r" id="rkAdpHeader" data-pr-sort-col="adp_sf">ADP</span>
      <span class="th-r">Grade</span>
    </div>

    <!-- Loading: flat skeleton rows in the board's own grid, so the
         swap to real rows keeps the geometry. Shown only on a cold
         load while a fetch is in flight, and never together with
         rendered rows (a refresh keeps the painted board and swaps
         the new payload in when it lands). -->
    <div id="rkLoading" class="sk-list" style="margin-top:4px;">
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:44%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:29%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pair pr-val"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="rk-pair pr-adp"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:37%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:25%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pair pr-val"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="rk-pair pr-adp"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:51%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:33%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pair pr-val"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="rk-pair pr-adp"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:41%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:24%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pair pr-val"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="rk-pair pr-adp"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:47%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:30%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pair pr-val"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="rk-pair pr-adp"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
      <div class="pr-grid-row rk-sk-row" aria-hidden="true"><span class="pr-rank"><span class="skeleton rk-sk-bar" style="width:24px"></span></span><span class="rk-player"><span class="skeleton rk-sk-bar rk-sk-name" style="width:39%"></span><span class="skeleton rk-sk-bar rk-sk-meta" style="width:27%"></span></span><span class="rk-pct"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-eff"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pct pr-brk"><span class="skeleton rk-sk-bar" style="width:20px"></span></span><span class="rk-pair pr-val"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="rk-pair pr-adp"><span class="skeleton rk-sk-bar" style="width:32px"></span><span class="skeleton rk-sk-bar" style="width:32px"></span></span><span class="pr-grade"><span class="skeleton rk-sk-bar" style="width:28px"></span></span></div>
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

  <!-- Class strength panel (data: /api/prospects/class-strength) -->
  <div id="rk-panel-class" class="card-body" style="display:none;padding-top:14px;">
    <div class="cs-filters">
      <div class="otc-day-filters cs-pos-chips" id="csPosSeg" role="group" aria-label="Filter by position">
        <button type="button" class="otc-day-filter" data-pos="QB" aria-pressed="false" onclick="csSetPos('QB')">QB</button>
        <button type="button" class="otc-day-filter" data-pos="RB" aria-pressed="false" onclick="csSetPos('RB')">RB</button>
        <button type="button" class="otc-day-filter" data-pos="WR" aria-pressed="false" onclick="csSetPos('WR')">WR</button>
        <button type="button" class="otc-day-filter" data-pos="TE" aria-pressed="false" onclick="csSetPos('TE')">TE</button>
      </div>
      <div class="cs-seg cs-seg-fmt" id="csFmtSeg">
        <button type="button" data-fmt="1QB" class="on" onclick="csSetFmt('1QB')">1QB</button>
        <button type="button" data-fmt="SF" onclick="csSetFmt('SF')">SF</button>
      </div>
    </div>

    <div class="cs-card-label">Heat Map</div>
    <div class="cs-scroll"><div class="cs-map-inner">
      <div class="cs-hm-head">
        <div class="cs-hm-super">
          <div class="hcls"></div><div class="rnd">Round 1</div><div class="rnd">Round 2</div><div class="rnd">Round 3</div><div class="rnd">Round 4</div>
        </div>
        <div class="cs-hm-seg">
          <div class="hcls">Class</div><div data-sort-band="0">Early<span class="cs-caret"></span></div><div data-sort-band="1">Mid<span class="cs-caret"></span></div><div data-sort-band="2">Late<span class="cs-caret"></span></div><div data-sort-band="3">Early<span class="cs-caret"></span></div><div data-sort-band="4">Mid<span class="cs-caret"></span></div><div data-sort-band="5">Late<span class="cs-caret"></span></div><div data-sort-band="6">Early<span class="cs-caret"></span></div><div data-sort-band="7">Mid<span class="cs-caret"></span></div><div data-sort-band="8">Late<span class="cs-caret"></span></div><div data-sort-band="9">Early<span class="cs-caret"></span></div><div data-sort-band="10">Mid<span class="cs-caret"></span></div><div data-sort-band="11">Late<span class="cs-caret"></span></div>
        </div>
      </div>
      <div id="csMap"></div>
    </div></div>
    <div id="csLoading" style="font-size:13px;color:var(--text-muted);padding:6px 0;">Loading class strength…</div>
    <div id="csError" style="display:none;font-size:13px;color:var(--text-muted);padding:6px 0;">Failed to load class strength. Please refresh.</div>
    <div id="csDrill" hidden>
      <div id="csDrillTitle"></div>
      <div id="csDrillSub"></div>
      <div class="cs-chart-legend">
        <span class="cs-lg-item"><i class="cs-lg-s"></i><span id="csLgYear"></span></span>
        <span class="cs-lg-item" id="csLgCmp" hidden><i class="cs-lg-c"></i><span id="csLgCmpYear"></span></span>
        <span class="cs-lg-item"><i class="cs-lg-d"></i>12-class avg</span>
      </div>
      <div id="csDrillChart">
        <div id="csDrillSvg"></div>
        <div id="csChartTip" hidden></div>
      </div>
      <div class="cs-drill-stats" id="csDrillStats"></div>
    </div>
    <div class="cs-card-label cs-pm-label">Positional Strength</div>
    <div class="cs-scroll"><div class="cs-pm-inner">
      <div class="cs-pm-head">
        <div class="hcls">Class</div><div data-sort-pos="QB">QB<span class="cs-caret"></span></div><div data-sort-pos="RB">RB<span class="cs-caret"></span></div><div data-sort-pos="WR">WR<span class="cs-caret"></span></div><div data-sort-pos="TE">TE<span class="cs-caret"></span></div>
      </div>
      <div id="csPosMap"></div>
    </div></div>
  </div><!-- end rk-panel-class -->

</div>

<!-- Class strength band popover -->
<div class="cs-pop" id="csPop" hidden></div>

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
  /* Title treatment comes from the shared .page-head-title rule in
     dashboard.css (22px/800, 20px on phones). */
  /* The global h1::after is a 300px centered sky bar meant for standalone
     hero titles; inside this card header it renders as a stray floating
     bar under the title. Suppress it (same opt-out as
     .wl-page-title / .compare-page-title in dashboard.css). */
  #rookiesTitle::after { display: none; }
  /* Export is the only .btn on this page and dashboard.css defines no
     .btn/.btn-ghost/.btn-sm at all, so it fell back to the UA button
     padding (1px 6px, 22px tall) in the global accent fill. Give it real
     ghost-button geometry, scoped to this card. It now sits on the
     count line (the Rankings count-row pattern), not the title row. */
  #prospectsCard .btn-ghost { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; min-height: 32px; background: transparent; border: 1px solid var(--border); border-radius: 8px; color: var(--text-muted); font-size: 12.5px; font-weight: 600; line-height: 1; white-space: nowrap; cursor: pointer; font-family: inherit; }
  #prospectsCard .btn-ghost:hover { color: var(--text); border-color: var(--accent); }
  #prospectsCard .btn-ghost svg { flex: none; }

  /* ===== View switch: smaller segmented, full width (the Rankings
     .pr-seg geometry: 3px inset, 6px 12px buttons at 12.5px, 6px
     inner radius, var(--radius-pill) outer radius) ===== */
  #prospectsCard .cs-viewbar { padding: 10px 0 0; }
  #prospectsCard .cs-viewbar .cs-seg { display: flex; width: 100%; box-sizing: border-box; padding: 3px; gap: 3px; border: 1px solid var(--border); border-radius: var(--radius-pill); background: var(--bg-alt, #f4f6f8); }
  #prospectsCard .cs-viewbar .cs-seg button { flex: 1; padding: 6px 12px; font-size: 12.5px; border-radius: 6px; }
  /* Class Strength filters: the 1QB / SF segment takes the same small
     .pr-seg geometry as the view switch above (not full width); the
     position filter is the board's chip row (no All chip). */
  #prospectsCard .cs-filters .cs-seg { display: inline-flex; padding: 3px; gap: 3px; border: 1px solid var(--border); border-radius: var(--radius-pill); background: var(--bg-alt, #f4f6f8); }
  #prospectsCard .cs-filters .cs-seg button { padding: 6px 12px; font-size: 12.5px; border-radius: 6px; }

  /* ===== Filter controls: compact stack (Rankings template) ===== */
  .filter-controls-container { display: flex; flex-direction: column; gap: 8px; padding: 12px 0 10px; border-bottom: 1px solid var(--border); margin-bottom: 10px; }
  .filter-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; justify-content: space-between; }
  .filter-row-primary { gap: 12px; }
  .filter-search { position: relative; flex: 1; min-width: 200px; }
  .filter-search input { width: 100%; height: 36px; padding: 8px 32px 8px 34px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-bg); color: var(--text); font-size: 13px; outline: none; box-sizing: border-box; font-family: inherit; }
  .filter-search .mag { position: absolute; left: 10px; top: 50%; transform: translateY(-50%); color: var(--text-muted); font-size: 13px; pointer-events: none; }
  /* Row 2 (compact controls, Kaedon 2026-12-16): ONE chip row.
     Position chips and the Sort chip share the boxier
     var(--radius-pill) (8px) chip style copied from Rankings
     .pr-head-row2 / .pr-sort-chip; the row is the anchor for the
     Sort menu, which hangs off its right edge. */
  .filter-row-secondary { padding-top: 0; flex-wrap: nowrap; align-items: center; justify-content: flex-start; }
  .rk-chip-row { position: relative; gap: 6px; }
  .rk-chip-row .filter-positions { gap: 4px; flex-wrap: nowrap; }
  .rk-chip-row .pos-pill { min-height: 36px; padding: 6px 13px; font-size: 13px; }
  .rk-vdiv { width: 1px; height: 22px; background: var(--border); margin: 0 3px; flex: none; }
  .rk-sort-chip { flex: none; display: inline-flex; align-items: center; gap: 5px; min-height: 36px; padding: 6px 12px; border-radius: var(--radius-pill); border: 1px solid var(--border); background: var(--card-bg); color: var(--text-muted); font: inherit; font-size: 13px; font-weight: 600; white-space: nowrap; cursor: pointer; }
  .rk-sort-chip #rkSortChipLabel { color: var(--accent); font-weight: 800; }
  .rk-sort-chip:hover { border-color: var(--accent); }
  .rk-sort-caret { font-size: 10px; line-height: 1; }
  .rk-sort-menu { position: absolute; right: 0; top: calc(100% + 6px); z-index: 1000; display: flex; flex-direction: column; gap: 2px; min-width: 168px; padding: 5px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; box-shadow: 0 8px 24px rgba(0,0,0,0.15); }
  .rk-sort-opt { border: 0; background: transparent; color: var(--text-muted); font: inherit; font-size: 13.5px; font-weight: 600; text-align: left; padding: 8px 10px; border-radius: 6px; cursor: pointer; white-space: nowrap; }
  .rk-sort-opt:hover { background: var(--accent-soft); }
  .rk-sort-opt.active { background: var(--accent-soft); color: var(--accent); font-weight: 800; }
  .filter-positions { display: flex; gap: 6px; flex-wrap: wrap; }
  .filter-sort { display: flex; align-items: center; gap: 8px; }
  .filter-label { font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: .04em; }
  .filter-sort select { padding: 7px 30px 7px 11px; border-radius: 9px; border: 1px solid var(--border); background: var(--card-bg); color: var(--text); font-size: 13px; font-weight: 600; cursor: pointer; outline: none; min-height: 36px; min-width: 128px; font-family: inherit; -webkit-appearance: none; appearance: none; background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E"); background-repeat: no-repeat; background-position: right 11px center; }
  .filter-sort select:hover { border-color: var(--accent); }
  /* Slim line: the class selector and Featured / All toggle as small
     muted text controls, no boxes (Rankings utility line). The class
     select keeps its real <select> (CSD enhanced), restyled flat:
     transparent, no border, accent value. */
  .rk-slim-line { display: flex; align-items: center; gap: 8px 16px; flex-wrap: wrap; font-size: 12.5px; color: var(--text-muted); }
  .rk-slim-class { gap: 5px; }
  .rk-slim-class .filter-label { text-transform: none; letter-spacing: 0; font-size: 12.5px; font-weight: 600; }
  .rk-slim-class select { min-height: 0; min-width: 0; padding: 2px 18px 2px 2px; border: 0; border-radius: 6px; background-color: transparent; color: var(--accent); font-size: 12.5px; font-weight: 800; background-position: right 2px center; }
  .rk-slim-class .csd-wrap { min-width: 0; }
  .rk-slim-class .csd-trigger { border: 0; background: transparent; color: var(--accent); font-size: 12.5px; font-weight: 800; padding: 2px 4px; min-height: 0; box-shadow: none; }
  .rk-slim-views { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; }
  .rk-slim-toggle { border: 0; background: none; padding: 2px 0; font: inherit; font-size: 12.5px; font-weight: 600; color: var(--text-muted); cursor: pointer; }
  .rk-slim-toggle.active { color: var(--accent); font-weight: 800; }
  .rk-slim-dot { color: var(--text-subtle); }
  /* Count row: Showing count left, Export right (Rankings pattern). */
  .rk-count-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin: 0 0 10px; }
  .rk-count-row #rkCount { margin: 0; }
  /* Desktop: the old bar fit search + pills on one line, so the
     compact stack pairs search and the chip row on one line too
     (the slim line under it), keeping the desktop stack at least
     as short as the bar it replaces. */
  @media (min-width: 769px) {
    .filter-controls-container { display: grid; grid-template-columns: minmax(220px, 360px) minmax(0, 1fr); grid-template-areas: "search chips" "slim slim"; column-gap: 14px; align-items: center; }
    .filter-row-primary { grid-area: search; }
    .rk-chip-row { grid-area: chips; }
    .rk-slim-line { grid-area: slim; }
    .filter-search { min-width: 0; }
  }

  /* ===== Board: pr-grid rows ===== */
  #rkCount { font-size: 13px; color: var(--text-muted); margin: 0 0 10px; }
  .pr-grid-row { display: grid; grid-template-columns: 76px minmax(0,1fr) 64px 64px 64px 92px 92px 72px; align-items: center; column-gap: 0; }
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
  /* Value / ADP pair cells: SF over 1QB, tiny format labels, right
     aligned. The pair stacks to the same height as the name + meta
     stack beside it, so rows never grow. A missing fact is a muted
     dash in its line, keeping the column rhythm. */
  .rk-pair { display: flex; flex-direction: column; align-items: flex-end; justify-content: center; gap: 2px; font-variant-numeric: tabular-nums; }
  .rk-pair-row { display: flex; align-items: baseline; gap: 5px; line-height: 1.2; white-space: nowrap; }
  .rk-pair-fmt { font-size: 8.5px; font-weight: 800; letter-spacing: .07em; color: var(--text-subtle); }
  .rk-pair-num { font-size: 12.5px; font-weight: 700; color: var(--text); }
  .rk-pair-num.dash { color: var(--text-muted); font-weight: 400; }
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
    #prospectsCard .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 60px 60px 60px 88px 88px 68px; column-gap: 0; }
  }
  @media (max-width: 768px) {
    /* GUI audit Fix 3: 11px floor for board chip labels on mobile
       (the In-Season chip was 10px at this width; the position badge
       is 11px at every width via the board row rule). */
    .m-early { font-size: 11px; }
    .filter-row-primary { flex-direction: column; align-items: stretch; }
    .filter-search { max-width: 100%; }
    /* Compact phone heights, the Rankings phone chip row: search and
       chips at 40px (44px only under the coarse-pointer floor). */
    .filter-search input { height: 40px; }
    .rk-chip-row { flex-wrap: nowrap; gap: 6px; }
    .rk-chip-row .filter-positions { flex: 1 1 0; min-width: 0; flex-wrap: nowrap; justify-content: flex-start; gap: 4px; }
    .rk-chip-row .pos-pill { flex: 1 1 0; min-width: 0; min-height: 40px; padding-left: 2px; padding-right: 2px; }
    .rk-vdiv { display: none; }
    .rk-sort-chip { min-height: 40px; padding: 6px 9px; font-size: 12.5px; }
    .filter-sort { min-width: 0; flex-direction: row; align-items: center; gap: 6px; }
    /* board: the breakout column yields first, like Age on the players board
       (scoped to #prospectsCard: dashboard.css carries global players-board
       .pr-grid-row phone rules that must not leak into this board) */
    #prospectsCard .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 54px 54px 84px 84px 46px !important; column-gap: 0; }
    .pr-brk, #rkBrkHeader { display: none !important; }
  }
  @media (max-width: 600px) {
    /* Header: Export stays on the title row (top right) instead of
       wrapping onto its own row. */
    #prospectsCard .card-header { flex-wrap: nowrap !important; }
    #prospectsCard .card-header .btn-ghost { flex: none; }
    .filter-controls-container { gap: 8px; padding: 10px 0; }
    .filter-row-primary { flex-direction: column; align-items: stretch; gap: 8px; }
    .filter-search { min-width: 0; }
    /* Position chips share their row with the Sort chip: equal flex
       widths fill what the Sort chip leaves, so neither strands. */
    .filter-positions { flex-wrap: nowrap; min-width: 0; align-items: center; }
    .filter-positions .pos-pill { flex: 1 1 0; min-width: 0; padding-left: 4px; padding-right: 4px; }
    #prospectsCard .pr-grid-row { grid-template-columns: 64px minmax(0,1fr) 50px 50px 80px 80px 56px !important; column-gap: 0; }
    .m-early { display: none; }
  }
  @media (max-width: 480px) {
    /* phone: rank | player | value | grade — the percentile legs
       yield first, then ADP, until only the Value pair survives
       beside Grade (ADP lives in the modal at this width) */
    #prospectsCard .pr-grid-row { grid-template-columns: 66px minmax(0,1fr) 70px 60px !important; column-gap: 0; }
    .pr-eff, #rkEffHeader { display: none !important; }
    .pr-prod, #rkProdHeader { display: none !important; }
    .pr-adp, #rkAdpHeader { display: none !important; }
    .pr-wl-star { font-size: 11px; margin-left: 4px; }
  }

  /* Hit-area floor (44px rule): coarse pointers only, the same
     floor Rankings applies to its segment, chips and count button. */
  @media (pointer: coarse) {
    #prospectsCard .cs-viewbar .cs-seg button { min-height: 44px; }
    #prospectsCard .cs-filters .cs-seg button { min-height: 44px; }
    .rk-sort-chip { min-height: 44px; }
    .rk-chip-row .pos-pill { min-height: 44px; }
    .rk-count-row .btn-ghost { min-height: 44px; }
    .rk-slim-toggle { min-height: 44px; display: inline-flex; align-items: center; }
  }

  /* Market columns with no data anywhere in the loaded class hide
     entirely (rk-no-value / rk-no-adp on the card, set by the client
     render and by SSR for the first paint): header cell, row cells
     and skeleton pairs go, and the grid loses the pair track so
     Grade closes up against the remaining columns. Each column
     gates on its own data. At phone width ADP is already hidden and
     Value is the only pair track, so only the no-value rule applies
     there. */
  #prospectsCard.rk-no-value #rkValHeader, #prospectsCard.rk-no-value .pr-val,
  #prospectsCard.rk-no-adp #rkAdpHeader, #prospectsCard.rk-no-adp .pr-adp { display: none !important; }
  #prospectsCard.rk-no-value .pr-grid-row, #prospectsCard.rk-no-adp .pr-grid-row { grid-template-columns: 76px minmax(0,1fr) 64px 64px 64px 92px 72px; }
  #prospectsCard.rk-no-value.rk-no-adp .pr-grid-row { grid-template-columns: 76px minmax(0,1fr) 64px 64px 64px 72px; }
  @media (max-width: 1100px) {
    #prospectsCard.rk-no-value .pr-grid-row, #prospectsCard.rk-no-adp .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 60px 60px 60px 88px 68px; }
    #prospectsCard.rk-no-value.rk-no-adp .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 60px 60px 60px 68px; }
  }
  @media (max-width: 768px) {
    #prospectsCard.rk-no-value .pr-grid-row, #prospectsCard.rk-no-adp .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 54px 54px 84px 46px !important; }
    #prospectsCard.rk-no-value.rk-no-adp .pr-grid-row { grid-template-columns: 72px minmax(0,1fr) 54px 54px 46px !important; }
  }
  @media (max-width: 600px) {
    #prospectsCard.rk-no-value .pr-grid-row, #prospectsCard.rk-no-adp .pr-grid-row { grid-template-columns: 64px minmax(0,1fr) 50px 50px 80px 56px !important; }
    #prospectsCard.rk-no-value.rk-no-adp .pr-grid-row { grid-template-columns: 64px minmax(0,1fr) 50px 50px 56px !important; }
  }
  @media (max-width: 480px) {
    /* ADP is already off at this width, so a no-ADP class alone
       keeps the phone template; only a missing Value track drops. */
    #prospectsCard.rk-no-adp .pr-grid-row { grid-template-columns: 66px minmax(0,1fr) 70px 60px !important; }
    #prospectsCard.rk-no-value .pr-grid-row { grid-template-columns: 66px minmax(0,1fr) 60px !important; }
    /* Both columns gone (a future class like 2027): the combined
       selector outranks the single-class rules above AND the
       combined 600px rule, so it must carry the phone template
       itself: rank | player | grade, grade on the far right.
       Without it the 600px combined template (rank | player |
       prod | eff | grade) kept its prod/eff tracks reserved even
       though those cells are display:none at this width, leaving
       grade stranded mid-row and the player track squeezed until
       names truncated. */
    #prospectsCard.rk-no-value.rk-no-adp .pr-grid-row { grid-template-columns: 66px minmax(0,1fr) 60px !important; }
  }

  /* Prospect report-card modal styles (and the .tag-chip family
     the comparables render with) live in static/dashboard.css,
     shared with the app.js fallback modal. */
</style>
"""
    body = body.replace("<!--RK_CLASS_OPTIONS-->", _rk_class_options())
    try:
        from data_building.rookie_pipeline.pipeline import (
            get_active_rookie_class as _rk_active_cls)
        _rk_year = str(int(_rk_active_cls()))
    except Exception:
        import datetime as _rk_dt
        _rk_year = str(_rk_dt.datetime.now().year)
    body = body.replace("<!--RK_CLASS_YEAR-->", _rk_year)
    body += _prospects_script_tag()
    return _inject_ssr_rows(body)


def _prospects_script_tag() -> str:
    """Versioned bundle tag for the board/modal JS (static/prospects.js).

    The rk* board, modal and compare code (~99 KB) used to ship inline
    in every prospects document, uncacheable; it now rides the same
    boot-minified, ?v=-versioned static pipeline as rankings.js /
    scorezone.js, so repeat visits parse it from cache. Deferred: the
    bundle runs after the document parses, when every element it
    touches exists (the inline RK_IS_ADMIN flag above still runs
    first, at parse time). Fail-soft: no tag on any error, matching
    the page's other degradations."""
    try:
        import hashlib
        from pathlib import Path

        from utils.static_minify import served_name

        served = served_name("prospects.js")
        raw = (Path(__file__).resolve().parents[2] / "static"
               / served).read_bytes()
        ver = hashlib.md5(raw).hexdigest()[:8]
    except Exception:
        return ""
    return f'\n<script src="/static/{served}?v={ver}" defer></script>'
