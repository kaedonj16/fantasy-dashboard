"""
Dynasty SEO hub pages: trade value chart, risers/fallers, rankings by position.
All pages are public (no league context required).
"""
from __future__ import annotations
import logging
import html
import re
from datetime import datetime

# Regex to detect raw pick IDs: "2027_5_early", "2027_1", "2028_3_mid", etc.
_PICK_ID_RE = re.compile(r'^\d{4}_\d+')
# Regex to detect formatted pick names: "2027 5th (Early)", "2027 1st", etc.
_PICK_NAME_RE = re.compile(r'^\d{4}\s+\d+(st|nd|rd|th)', re.IGNORECASE)
# Max pick round to show (rounds 4+ are filtered out even if position isn't "PICK")
_MAX_PICK_ROUND = 3


def _pick_round(p: dict) -> int | None:
    """Return pick round from player_id or formatted name, or None if not a pick."""
    pid  = str(p.get("player_id") or "")
    name = p.get("name") or ""
    m = _PICK_ID_RE.match(pid)
    if m:
        try:
            return int(pid.split("_")[1])
        except (IndexError, ValueError):
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    m2 = _PICK_NAME_RE.match(name)
    if m2:
        try:
            return int(re.split(r'\s+', name)[1])
        except (IndexError, ValueError):
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    return None


def _should_skip_mover(p: dict) -> bool:
    """Return True if this mover entry should be hidden from the risers/fallers page."""
    pos  = (p.get("position") or "").upper()
    name = p.get("name") or ""
    # Explicit skip positions
    if pos in ("PICK", "K", "DEF"):
        return True
    # Fallback "Player {raw_id}" names -- data never resolved a real name
    if name.startswith("Player ") and "_" in name:
        return True
    # Raw pick IDs stored as names (e.g. "2027_5_early" or "2027 5th (Early)")
    if _PICK_ID_RE.match(name) or _PICK_NAME_RE.match(name):
        rd = _pick_round(p)
        return rd is None or rd > _MAX_PICK_ROUND
    return False

# Matches the canonical .pos-badge palette (dashboard.css) so a position is the
# same color on the top-movers page as everywhere else.
_POS_COLOR = {
    "QB": "#3b82f6", "RB": "#22c55e", "WR": "#f59e0b",
    "TE": "#8b5cf6", "K": "#c92c68", "DEF": "#475569",
}

def _pc(pos: str) -> str:
    return _POS_COLOR.get((pos or "").upper(), "#94a3b8")


def _rank_arrow(change: int | None) -> str:
    if not change:
        return '<span class="dvt-change dvt-change-flat">-</span>'
    if change > 0:
        return f'<span class="dvt-change dvt-change-up">&#9650; {change}</span>'
    return f'<span class="dvt-change dvt-change-down">&#9660; {abs(change)}</span>'


def _tier_label(value: float) -> str:
    if value >= 850: return "ELITE"
    if value >= 650: return "GREAT"
    if value >= 400: return "GOOD"
    if value >= 150: return "SOLID"
    return "DEPTH"


def _val_color(value: float) -> str:
    # Same hue ladder as the original scale (sky / violet / blue / slate),
    # darkened two steps so every band clears readable contrast on BOTH the
    # light default theme and the dark theme. The old GOOD band (#e2e8f0)
    # sat at ~1.2:1 on the light background and rendered near-invisible
    # (Caleb Williams' 463 on /rankings/dynasty). Worst band here is now
    # ~3.9:1 on light (#f8fafc) and ~3.9:1 on dark (#020617).
    if value >= 850: return "#0284c7"
    if value >= 650: return "#8b5cf6"
    if value >= 400: return "#2563eb"
    return "#64748b"


# ── Dynasty Trade Value Chart ─────────────────────────────────────────────────

def _dynasty_pos_nav_html(
    position: str | None = None,
    fmt: str = "1qb",
    show_all: bool = False,
    mark_active: bool = True,
) -> str:
    """The shared dynasty positional nav (All / QB / RB / WR / TE links to
    the /rankings/dynasty* pages), rendered with the one .rnk-pos-nav /
    .rnk-nav-btn component every rankings surface uses.

    ``mark_active`` is False on surfaces that are not themselves a
    rankings page (the trade value chart), where no item is current.
    """
    pos_filter = (position or "").upper() if position else None
    qs = f"?format={fmt}" + ("&show=all" if show_all else "")
    items = [
        ("All",  "/rankings/dynasty" + qs),
        ("QB",   "/rankings/dynasty-qb" + qs),
        ("RB",   "/rankings/dynasty-rb" + qs),
        ("WR",   "/rankings/dynasty-wr" + qs),
        ("TE",   "/rankings/dynasty-te" + qs),
    ]
    active_path = (
        (f"/rankings/dynasty-{pos_filter.lower()}" if pos_filter else "/rankings/dynasty") + qs
        if mark_active else ""
    )
    links = "".join(
        f'<a class="rnk-nav-btn{" rnk-nav-btn-active" if path == active_path else ""}" href="{path}">{label}</a>'
        for label, path in items
    )
    return f'<div class="rnk-pos-nav">{links}</div>'


def build_dynasty_value_chart_body(value_table: list[dict], as_of_date: str | None = None) -> str:
    """Full-page dynasty trade value chart table."""
    from dashboard_services.pages.player_page import slugify

    date_str = as_of_date or datetime.now().strftime("%B %Y")

    rows = [
        r for r in value_table
        if (r.get("position") or "").upper() not in ("PICK", "K", "DEF")
        and float(r.get("value") or 0) > 0
    ]
    # Deliberate default: this chart's canonical sort is 1QB (its tier
    # bands are 1QB bands), the same 1QB basis the rankings hub and the
    # rest of the site's public dynasty surfaces default to (player
    # pages lead with the 1QB value, the trade calculator's guest
    # default is 1QB, the rankings SSR public default is 1QB). This
    # chart has no format toggle, so its basis is labeled in the
    # subtitle instead: "Ranked by 1QB value".
    rows.sort(key=lambda r: float(r.get("value") or 0), reverse=True)

    positions = ["All", "QB", "RB", "WR", "TE"]
    pos_btns = "".join(
        f'<button type="button" class="otc-day-filter dvt-pos-btn{" dvt-pos-btn-active" if p == "All" else ""}" '
        f'data-pos="{p}">{p}</button>'
        for p in positions
    )

    # Tier divider tracking
    TIERS = [
        (850, "ELITE"),
        (650, "GREAT"),
        (400, "GOOD"),
        (150, "SOLID"),
        (0,   "DEPTH"),
    ]
    last_tier = None

    table_rows = ""
    for rank, row in enumerate(rows, 1):
        name   = row.get("name") or "Unknown"
        pos    = (row.get("position") or "").upper()
        team   = row.get("team") or ""
        age    = row.get("age")
        val    = float(row.get("value") or 0)
        sf_val = float(row.get("sf_value") or 0)
        plabel = row.get("pos_rank_label") or ""
        change = row.get("rank_change_7d")
        slug   = slugify(name)

        # Numeric sort key for the "Pos Rank" label (e.g. "QB12" -> "QB0012")
        # so the generic table sorter orders ranks numerically, not
        # lexicographically ("QB10" before "QB2").
        _pm = re.search(r"(\d+)", plabel or "")
        _psort = f"{pos}{int(_pm.group(1)):04d}" if _pm else ""

        tier = _tier_label(val)
        if tier != last_tier:
            table_rows += (
                f'<tr class="dvt-tier-divider" data-pos="ALL">'
                f'<td colspan="7"><span class="dvt-tier-label dvt-tier-{tier.lower()}">{tier}</span></td>'
                f'</tr>'
            )
            last_tier = tier

        val_color  = _val_color(val)
        sf_color   = _val_color(sf_val)
        pos_border = _pc(pos)

        table_rows += (
            f'<tr data-pos="{html.escape(pos)}" class="dvt-row">'
            f'<td class="dvt-rank">{rank}</td>'
            f'<td class="dvt-name-cell" style="--pos-color:{pos_border};" data-sort-value="{html.escape(name, quote=True)}">'
            f'<div class="dvt-name-inner">'
            f'<span class="dvt-pos-badge" style="background:{pos_border};">{html.escape(pos)}</span>'
            f'<a class="dvt-player-link" href="/player/{slug}/trade-value">{html.escape(name)}</a>'
            f'<span class="dvt-team">{html.escape(team)}</span>'
            f'</div>'
            f'</td>'
            f'<td class="dvt-val" style="color:{val_color};">{val:.0f}</td>'
            f'<td class="dvt-val dvt-sf" style="color:{sf_color};">{sf_val:.0f}</td>'
            f'<td class="dvt-pos-rank" data-sort-value="{_psort}">{html.escape(plabel)}</td>'
            f'<td class="dvt-age">{age or "-"}</td>'
            f'<td data-sort-value="{int(change) if change else 0}">{_rank_arrow(change)}</td>'
            f'</tr>'
        )

    player_count = len(rows)

    # Additive positional nav to the /rankings/dynasty* pages, the same
    # shared component the rankings hub renders. The in-page position
    # filter buttons in .dvt-controls below are unchanged; these links
    # are the crawlable path to the per-position rankings pages, which
    # the chart previously never linked. The chart is a 1QB surface, so
    # the links carry the 1QB format like the hub's default view.
    pos_nav_html = _dynasty_pos_nav_html(fmt="1qb", mark_active=False)

    return f"""
<div class="dvt-page">
  <div class="dvt-hero">
    <h1 class="dvt-title">Dynasty Fantasy Football Trade Value Chart</h1>
    <p class="dvt-subtitle">Updated {html.escape(date_str)} · Ranked by 1QB value</p>
    <div class="dvt-stat-pills">
      <span class="dvt-stat-pill"><strong>{player_count}</strong> players</span>
      <span class="dvt-stat-pill">1QB &amp; Superflex</span>
    </div>
  </div>

  {pos_nav_html}

  <div class="dvt-controls">
    <div class="otc-day-filters dvt-pos-filter">{pos_btns}</div>
    <input type="search" class="dvt-search" id="dvtSearch" placeholder="Search player...">
  </div>

  <div class="dvt-table-wrap">
    <table class="dvt-table" id="dvtTable" data-sortable>
      <thead>
        <tr>
          <th class="dvt-rank">#</th>
          <th class="dvt-player">Player</th>
          <th class="dvt-val" title="1QB Dynasty Value">1QB</th>
          <th class="dvt-val" title="Superflex Dynasty Value">SF</th>
          <th class="dvt-pos-rank">Pos Rank</th>
          <th class="dvt-age">Age</th>
          <th title="7-Day Rank Change">7d</th>
        </tr>
      </thead>
      <tbody id="dvtBody">
        {table_rows}
      </tbody>
    </table>
  </div>

  <div class="dvt-seo-content">
    <h2>How to Use Dynasty Trade Values</h2>
    <p>Dynasty fantasy football trade values represent what a player is worth in a trade
    based on real transaction data and statistical modeling. Unlike redraft, dynasty values
    factor in age, positional scarcity, and long-term production curves.</p>

    <h2>1QB vs Superflex Dynasty Values</h2>
    <p>In Superflex leagues, QBs are significantly more valuable because a second quarterback
    can start. This inflates QB values by 20&ndash;40% compared to standard 1QB formats.
    Use the SF column when evaluating trades in your Superflex league.</p>

    <h2>How Often Do Values Update?</h2>
    <p>BR Fantasy updates dynasty trade values regularly using a hybrid model that combines
    real trade data from thousands of dynasty leagues, advanced analytics, and market
    consensus. Values shift based on performance, injuries, and trade volume.</p>
  </div>
</div>

<script data-br-rerun>
(function() {{
  var search = document.getElementById("dvtSearch");
  var body   = document.getElementById("dvtBody");
  var rows   = Array.from(body ? body.querySelectorAll("tr.dvt-row") : []);
  var dividers = Array.from(body ? body.querySelectorAll("tr.dvt-tier-divider") : []);
  var activePos = "All";

  function filter() {{
    var q = (search ? search.value : "").toLowerCase().trim();
    var visibleByTier = {{}};

    rows.forEach(function(r) {{
      var pos  = r.dataset.pos || "";
      var link = r.querySelector(".dvt-player-link");
      var name = link ? link.textContent.toLowerCase() : "";
      var posOk  = activePos === "All" || pos === activePos;
      var nameOk = !q || (typeof brScorePlayerName === 'function' ? brScorePlayerName(name, q) > 0 : name.indexOf(q) !== -1);
      var show   = posOk && nameOk;
      r.style.display = show ? "" : "none";

      // Track which tiers have visible rows (for divider visibility)
      if (show) {{
        var prev = r;
        while ((prev = prev.previousElementSibling)) {{
          if (prev.classList.contains("dvt-tier-divider")) {{
            visibleByTier[prev.dataset.tier || prev.querySelector(".dvt-tier-label")?.textContent] = true;
            break;
          }}
        }}
      }}
    }});

    // Show tier dividers only when filtering by position (not text search)
    dividers.forEach(function(d) {{ d.style.display = q ? "none" : ""; }});
  }}

  if (search) search.addEventListener("input", filter);

  document.querySelectorAll(".dvt-pos-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll(".dvt-pos-btn").forEach(function(b) {{
        b.classList.remove("dvt-pos-btn-active");
      }});
      btn.classList.add("dvt-pos-btn-active");
      activePos = btn.dataset.pos;
      filter();
    }});
  }});
}})();
</script>
"""


# ── AdSense Tier 3: dynasty trade value chart editorial ──────────────────────
# Unique long-form copy for /dynasty-trade-value-chart only. The chart route
# passes this block to page_players via its _extra_editorial parameter, so the
# shared /players page renders exactly as before. No em dashes (site rule).

_CHART_EDITORIAL_HTML = """
<section class="static-section" data-tier3="chart-editorial" style="max-width:860px;margin:22px auto 0;">
  <h2 class="static-section-title">How to read this chart</h2>
  <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
    Every row on this chart is a price, not a prediction. The number estimates what the
    rest of a dynasty league would give up to acquire that player today, on one shared
    scale that covers quarterbacks, running backs, receivers, tight ends and rookie
    picks. A receiver valued at 42 and a running
    back valued at 42 cost the same to acquire, even though they score and age
    differently. Read the gaps, not just the
    order. Two players separated by two or three points are effectively tied, and the
    choice between them belongs to roster fit. Two players separated by twenty points
    sit in different tiers, and no amount of fit closes that gap without extra pieces
    in the deal.
  </p>
  <h2 class="static-section-title">How the values are built</h2>
  <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
    BR Fantasy values blend real dynasty trade data and market prices with what a
    player is actually doing on the field. The market side comes from completed league
    to league trades, startup pricing and consensus value across the dynasty
    community. The model side layers in recent production, opportunity metrics such
    as snap share, target share and backfield share, and positional age curves that
    discount running backs early while letting receivers and quarterbacks hold value
    longer. Values are
    recalculated daily, with guardrails so one loud game moves a price instead of
    rebuilding it. A breakout has to show up in the role, in snaps and touches over
    several weeks, before the full repricing lands.
  </p>
  <h2 class="static-section-title">1QB and Superflex: use the right column</h2>
  <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
    The chart carries separate values for 1QB and Superflex because format changes
    the price of the scarcest position. In a 1QB league you start one passer,
    streamable options sit on waivers, and quarterbacks are correctly discounted. In
    Superflex you can start a second quarterback every week, only 32 passers hold NFL
    starting jobs, and even a mid tier starter becomes a weekly lineup asset. The
    same young quarterback can be a bench piece on the 1QB side and a cornerstone on
    the Superflex side. Always read the column that matches your league. Grading a
    Superflex deal with 1QB numbers underprices every quarterback in it, and it is a
    common way to talk yourself into a trade you regret.
  </p>
  <h2 class="static-section-title">Rookie picks sit on the same scale</h2>
  <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
    Draft picks are priced on this chart beside the players, because a pick is a
    player you have not named yet. An early first round pick carries the value of
    the prospect pool it is likely to draw from, discounted for the wait and for
    the chance the class disappoints. A late first is a different asset from an
    early first even in the same draft, and the chart prices them separately for
    exactly that reason. When you trade a player for a pick, you are not leaving
    the value system, you are swapping a known career for a priced range of
    careers. The further out the draft year, the wider that range and the deeper
    the discount, which is why a first two years away costs less than the same
    slot this spring.
  </p>
  <h2 class="static-section-title">How to spot a price that has not caught up</h2>
  <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
    Values update daily, but a price can still lag a role change by a week or
    two, and that lag is where good trades live. The tell is a player whose
    opportunity moved before his production did: snap share and target share up
    over three weeks, box score still quiet. The reverse lag marks a sell: a
    price still living on a touchdown streak while the role underneath it has
    already shrunk. Neither lag lasts. The chart closes both as the new role
    turns into points or fails to, so the work is checking the role before you
    pay the price, not after. The
    <a href="/guides/usage-over-box-score">usage over box score guide</a> walks
    through that check in full.
  </p>
  <h2 class="static-section-title">From the chart to a trade offer</h2>
  <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
    Use the chart in two passes. First, price the names you already have in mind and
    look for the tier break: the point where value drops off tells you what a fair
    package has to contain. Second, scan the band just below your target for cheaper
    players with similar roles, because the best offer is often the cheaper player
    with a similar role. When a package looks close, take it
    to the <a href="/trade">trade calculator</a>, set your league format, size and
    scoring, and grade both sides with every pick included. For the full method
    behind these numbers, read the
    <a href="/guides/dynasty-trade-value">dynasty trade value guide</a>, and check
    <a href="/top-movers">top movers</a> before you send anything, so you know which
    direction each name is moving.
  </p>
</section>
"""


def build_chart_editorial_html() -> str:
    """Tier 3 editorial block rendered only on /dynasty-trade-value-chart."""
    return _CHART_EDITORIAL_HTML


# ── Risers & Fallers ──────────────────────────────────────────────────────────

# AdSense Tier 3: unique editorial for /top-movers, appended after the short
# legacy explainer in build_risers_fallers_body. No em dashes (site rule).
_TOP_MOVERS_EDITORIAL_HTML = """
  <div class="rf-seo-content" data-tier3="top-movers-editorial">
    <h2>What actually moves dynasty value</h2>
    <p>Five forces move a dynasty price. Production is the loudest: points change
    minds, and a month of strong scoring reprices a player whether the role changed
    or not. Opportunity is the force that lasts: a new starting job, a rising snap
    share or a bigger slice of team targets changes what a player will score for the
    rest of the season, not just last week. Injury moves prices in both directions,
    discounting the player who is out and inflating the backup who inherits the role.
    Age moves prices slowly and
    then suddenly, as a player crosses the part of his positional curve where the
    market stops paying for future seasons. Sentiment ties the rest together: once a
    league makes up its mind, prices can run ahead of the evidence in either
    direction.</p>

    <h2>Why the 7, 30 and 90 day windows tell different stories</h2>
    <p>The short window is a reaction window. Seven days captures one game, one
    injury report and one round of group chat conviction, so it is the best place to
    find overreactions and the worst place to find proof. Thirty days is a role
    window: a month is long enough for snap and target trends to separate a real
    depth chart change from a single game plan. Ninety days is a repricing window,
    where age, situation and a full stretch of production have had time to reset
    what the market believes. A player rising on all three windows is usually a
    genuine breakout. A player rising only on the shortest one is a question to
    investigate, not a conclusion.</p>

    <h2>How to act on a move</h2>
    <p>Start with the role, not the arrow. If a faller kept his snaps and targets and
    only lost touchdowns and yardage luck, the dip is a buying window: see the
    <a href="/guides/buy-low-sell-high">buy low and sell high guide</a> for how to
    price it. If a riser gained value on touchdowns while his share of the offense
    stood still, the spike is a selling window. When a move checks out, grade the actual
    package in the <a href="/trade">trade calculator</a> with your format set
    correctly.</p>
  </div>
"""


def _top_movers_editorial_redraft_html() -> str:
    """Tier 3 editorial for the redraft view of /top-movers.

    The dynasty block's mechanics (production, opportunity, injury,
    sentiment) carry over, but its age-curve and future-seasons framing is
    dynasty-only, so the redraft view gets its own shorter block instead of
    a word-swapped copy. No em dashes (site rule).
    """
    return """
  <div class="rf-seo-content" data-tier3="top-movers-editorial-redraft">
    <h2>What actually moves redraft value</h2>
    <p>Four forces move a redraft price during the season. Production is the
    loudest: points change minds, and a few strong weeks reprice a player
    whether the role changed or not. Opportunity is the force that lasts: a
    new starting job, a rising snap share or a bigger slice of team targets
    changes what a player will score for the rest of this season, not just
    last week. Injury moves prices in both directions, discounting the
    player who is out and inflating the backup who inherits the role.
    Sentiment ties the rest together: once a league makes up its mind,
    prices can run ahead of the evidence in either direction.</p>

    <h2>Why the 7, 30 and 90 day windows tell different stories</h2>
    <p>The short window is a reaction window. Seven days captures one game
    and one injury report, so it is the best place to find overreactions
    and the worst place to find proof. Thirty days is a role window: a
    month is long enough for snap and target trends to separate a real
    depth chart change from a single game plan. Ninety days reaches back
    toward draft season, when prices were set by projection instead of
    production. A player rising on all three windows is usually a genuine
    breakout. A player rising only on the shortest one is a question to
    investigate, not a conclusion.</p>

    <h2>How to act on a move</h2>
    <p>Start with the role, not the arrow. If a faller kept his snaps and
    targets and only lost touchdowns and yardage luck, the dip is a buying
    window: see the <a href="/guides/buy-low-sell-high">buy low and sell
    high guide</a> for how to price it. If a riser gained value on
    touchdowns while his share of the offense stood still, the spike is a
    selling window. When a move checks out, grade the actual package in
    the <a href="/trade">trade calculator</a> with your format set
    correctly.</p>
  </div>
"""


# Filter changes on /top-movers swap in place instead of reloading the
# page. The toggle links stay real crawlable hrefs (SEO + no-JS fallback);
# this script intercepts plain clicks, fetches the same URL, and swaps the
# title, subtitle, toggle groups, grid and explainer from the returned
# page, which is rendered by the exact same server path, so the numbers
# can never drift from a full load. Any failure falls back to the old
# behaviour: a normal navigation to the href. Document-level delegation
# plus the window guard keep it working (exactly once) across the app.js
# soft-nav swaps that re-run inline page scripts; no top-level let/const,
# per the soft-nav re-execution rule in static/app.js.
_TOP_MOVERS_SWAP_SCRIPT = """
<script>
(function () {
  if (window.__brTopMoversSwap) return;
  window.__brTopMoversSwap = 1;
  var seq = 0;

  function page() { return document.querySelector(".rf-page"); }

  function copyHtml(sel, from, to) {
    var s = from.querySelector(sel);
    var d = to.querySelector(sel);
    if (s && d) d.innerHTML = s.innerHTML;
  }

  function swap(url, push, opts) {
    var pg = page();
    if (!pg || !window.fetch || !window.DOMParser) {
      if (opts && opts.noNav) return Promise.reject(new Error("top movers swap unavailable"));
      window.location.href = url;
      return Promise.resolve();
    }
    var my = ++seq;
    pg.classList.add("rf-loading");
    var grid = pg.querySelector(".rf-grid");
    if (grid) grid.setAttribute("aria-busy", "true");
    return fetch(url, { credentials: "same-origin" })
      .then(function (r) {
        if (!r.ok) throw new Error("top movers fetch failed");
        return r.text();
      })
      .then(function (html) {
        if (my !== seq) return;
        var doc = new DOMParser().parseFromString(html, "text/html");
        var np = doc.querySelector(".rf-page");
        if (!np) throw new Error("top movers page missing");
        var newTitle = np.querySelector(".rf-title");
        var curTitle = pg.querySelector(".rf-title");
        if (newTitle && curTitle) curTitle.textContent = newTitle.textContent;
        ["days", "format"].forEach(function (g) {
          var s = np.querySelector('[data-rf-group="' + g + '"]');
          var d = pg.querySelector('[data-rf-group="' + g + '"]');
          if (s && d) d.innerHTML = s.innerHTML;
        });
        copyHtml(".rf-grid", np, pg);
        copyHtml("#rfWhy", np, pg);
        if (doc.title) document.title = doc.title;
        var newDesc = doc.querySelector('meta[name="description"]');
        var curDesc = document.querySelector('meta[name="description"]');
        if (newDesc && curDesc) {
          curDesc.setAttribute("content", newDesc.getAttribute("content") || "");
        }
        if (push && window.history) {
          history.pushState({ brTopMovers: 1 }, "", url);
        }
        pg.classList.remove("rf-loading");
        var doneGrid = pg.querySelector(".rf-grid");
        if (doneGrid) doneGrid.removeAttribute("aria-busy");
      })
      .catch(function (err) {
        if (my !== seq) return;
        pg.classList.remove("rf-loading");
        var doneGrid = pg.querySelector(".rf-grid");
        if (doneGrid) doneGrid.removeAttribute("aria-busy");
        if (opts && opts.noNav) throw err;
        window.location.href = url;
      });
  }

  // Targeted refresh: re-run the page's own section swap against the
  // current URL (same copy set as a filter change, without the
  // navigation fallback -- a failed swap rejects so the refresh can
  // fall back instead).
  window.brPageRefresh = function () {
    if (!page()) {
      delete window.brPageRefresh;
      return Promise.resolve();
    }
    return swap(window.location.href, false, { noNav: true });
  };

  document.addEventListener("click", function (e) {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey ||
        e.shiftKey || e.altKey) return;
    var a = e.target && e.target.closest ? e.target.closest("a.rf-tf-opt") : null;
    if (!a) return;
    var pg = page();
    if (!pg || !pg.contains(a)) return;
    e.preventDefault();
    if (a.classList.contains("is-active")) return;
    swap(a.href, true);
  });

  window.addEventListener("popstate", function () {
    if (window.location.pathname === "/top-movers" && page()) {
      swap(window.location.href, false);
    }
  });
})();
</script>
"""


# Rows shown per side on the Top Movers board. The route fetches a much
# deeper candidate pool than this (see top_movers_page) and the board
# takes its rows only AFTER the _should_skip_mover eligibility filter
# runs, so rows the board never shows (draft picks, K/DEF, unresolved
# names) can never crowd eligible players out of the board.
_TOP_MOVERS_BOARD_LIMIT = 20


def build_risers_fallers_body(movers: dict, as_of_date: str | None = None,
                              signed_in: bool = False, days: int = 7,
                              scoring_format: str = "dynasty",
                              board_limit: int = _TOP_MOVERS_BOARD_LIMIT) -> str:
    """Weekly risers and fallers page.

    signed_in: when True, player names render as clickable spans that open the
    in-app player modal (via the global [data-player-id] handler) instead of
    anchors that navigate to the public player page. Guests keep the crawlable
    <a> link for SEO.

    days: active timeframe window (7/30/90). Drives the timeframe toggle so the
    selected range is highlighted; each option is a crawlable ?days= link.
    With JS, _TOP_MOVERS_SWAP_SCRIPT swaps the filtered board in place on
    click instead of reloading; the hrefs remain the no-JS fallback.

    scoring_format: "dynasty" (default) or "redraft". Redraft swaps the
    title, subtitle and explanatory copy to the redraft frame, and every
    toggle link preserves both ?days= and ?format= so the two toggles
    compose. Redraft history only began accruing in late October 2026, so
    the longer windows are legitimately sparse until it builds.

    board_limit: rows rendered per side, applied after the eligibility
    filter so callers may pass a deeper candidate pool than the board
    shows (the route does exactly that).
    """
    from dashboard_services.pages.player_page import slugify

    _redraft = str(scoring_format or "dynasty").strip().lower() == "redraft"
    _fmt_word = "Redraft" if _redraft else "Dynasty"
    _fmt_word_l = "redraft" if _redraft else "dynasty"
    _fmt_query = "&format=redraft" if _redraft else ""

    date_str    = as_of_date or datetime.now().strftime("%B %d, %Y")
    latest_date = movers.get("latest_date", "")
    comp_date   = movers.get("comparison_date", "")
    # Eligibility first, board size second: slicing before the skip
    # filter lets hidden rows (e.g. draft picks, whose values can swing
    # far harder than any player's) occupy every slot on a side and
    # starve it to the empty state even while eligible players moved.
    risers      = [p for p in (movers.get("risers")  or []) if not _should_skip_mover(p)][:board_limit]
    fallers     = [p for p in (movers.get("fallers") or []) if not _should_skip_mover(p)][:board_limit]

    def _player_row(p: dict, direction: str) -> str:
        name   = p.get("name") or "Unknown"
        pos    = (p.get("position") or "").upper()
        team   = p.get("team") or ""
        val    = float(p.get("new_value") or p.get("value") or 0)
        change = float(p.get("change") or p.get("delta") or 0)
        slug   = slugify(name)
        sign   = "+" if change >= 0 else ""
        accent = _pc(pos)
        delta_color = "var(--win)" if direction == "riser" else "var(--loss)"
        # Percent change is measured against the pre-move (baseline) value, not the
        # post-move value - dividing by the new value understates a rise and
        # overstates a drop. Use old_value when present, else back it out (new - delta).
        _old = p.get("old_value")
        baseline = float(_old) if _old not in (None, "") else (val - change)
        pct = abs(change / baseline * 100) if baseline else 0
        pct_str = f"{pct:.0f}%" if pct >= 1 else ""
        # Real players (not draft picks) carry data-player-id so the in-app player
        # modal opens for signed-in users; logged-out visitors follow the href to
        # the public player page (handled by the global click handler in app.js).
        pid = str(p.get("player_id") or "")
        is_real = bool(pid) and pos != "PICK" and "_" not in pid
        data_attrs = ""
        if is_real:
            data_attrs = (
                f' data-player-id="{html.escape(pid, quote=True)}"'
                f' data-player-name="{html.escape(name, quote=True)}"'
            )
        # Signed-in users get a click-to-open-modal span (no href to race with
        # the delegated handler); guests/picks keep the crawlable public link.
        if is_real and signed_in:
            name_el = (
                f'<span class="rf-name player-clickable" role="button" tabindex="0"'
                f'{data_attrs}>{html.escape(name)}</span>'
            )
        else:
            name_el = (
                f'<a class="rf-name" href="/player/{slug}/trade-value"{data_attrs}>'
                f'{html.escape(name)}</a>'
            )
        return (
            f'<div class="rf-row" style="--pos-accent:{accent};">'
            f'<div class="rf-left-bar"></div>'
            f'<div class="rf-info">'
            f'<span class="rf-pos-badge" style="background:{accent};">{html.escape(pos)}</span>'
            f'{name_el}'
            f'<span class="rf-team">{html.escape(team)}</span>'
            f'</div>'
            f'<div class="rf-val-wrap">'
            f'<span class="rf-val">{val:.0f}</span>'
            f'<span class="rf-delta" style="color:{delta_color};">{sign}{change:.0f}'
            f'{f" <small>({pct_str})</small>" if pct_str else ""}</span>'
            f'</div>'
            f'</div>'
        )

    risers_html  = "".join(_player_row(p, "riser")  for p in risers)
    fallers_html = "".join(_player_row(p, "faller") for p in fallers)

    _rf_empty = (
        '<div class="empty-state is-compact">'
        '<span class="empty-state-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19V5"/>'
        '<path d="M4 19h16"/><path d="m7 14 3-3 3 2 4-5"/></svg></span>'
        '<p class="empty-state-msg">No movement to show yet - check back once values shift.</p>'
        '</div>'
    )
    if not risers_html:
        risers_html = _rf_empty
    if not fallers_html:
        fallers_html = _rf_empty

    range_note = (
        f"Comparing {html.escape(str(comp_date))} to {html.escape(str(latest_date))}"
        if comp_date and latest_date else html.escape(date_str)
    )

    # Honest window label: when the format's history does not reach back
    # the full requested window (redraft tracking began late October
    # 2026, so a 90d redraft board compares against the oldest redraft
    # snapshot there is), say so on the board instead of letting the 90d
    # toggle claim a window the data does not cover.
    _window_note = ""
    if comp_date and latest_date:
        try:
            _span_days = (
                datetime.fromisoformat(str(latest_date)).date()
                - datetime.fromisoformat(str(comp_date)).date()
            ).days
        except Exception:
            _span_days = None
        if _span_days is not None and 0 <= _span_days < days:
            _window_note = (
                f'<p class="rf-updated">{range_note}. {_fmt_word} value '
                f'history only reaches back {_span_days} days, so this '
                f'board uses the oldest snapshot available.</p>'
            )

    _win_word = {7: "this week", 30: "over the last 30 days", 90: "over the last 90 days"}.get(days, "this week")

    def _tf_opt(d: int, lbl: str) -> str:
        active = d == days
        cls = "otc-day-filter rf-tf-opt is-active" if active else "otc-day-filter rf-tf-opt"
        aria = ' aria-current="true"' if active else ""
        return f'<a class="{cls}" href="/top-movers?days={d}{_fmt_query}"{aria}>{lbl}</a>'

    _toggle = "".join(_tf_opt(d, lbl) for d, lbl in ((7, "7d"), (30, "30d"), (90, "90d")))
    toggle_html = f'<div class="otc-day-filters rf-timeframe" role="group" aria-label="Timeframe" data-rf-group="days">{_toggle}</div>'

    def _fmt_opt(fmt: str, lbl: str) -> str:
        active = (fmt == "redraft") == _redraft
        cls = "otc-day-filter rf-tf-opt is-active" if active else "otc-day-filter rf-tf-opt"
        aria = ' aria-current="true"' if active else ""
        href = f"/top-movers?days={days}" + ("&format=redraft" if fmt == "redraft" else "")
        return f'<a class="{cls}" href="{href}"{aria}>{lbl}</a>'

    _fmt_toggle = _fmt_opt("dynasty", "Dynasty") + _fmt_opt("redraft", "Redraft")
    fmt_toggle_html = (
        f'<div class="otc-day-filters rf-timeframe" role="group" '
        f'aria-label="Value format" data-rf-group="format">{_fmt_toggle}</div>'
    )

    if _redraft:
        _why_section = f"""
  <div class="rf-seo-content">
    <h2>Why Do Redraft Values Change?</h2>
    <p>Redraft trade values shift with production, role changes, injury
    reports and schedule, all inside a single season: there is no future
    year to fall back on, so a lost role or a multi-week absence reprices a
    player fast. Big risers typically follow breakout performances or an
    expanded role; big fallers often reflect injuries or increased
    competition.</p>

    <h2>How to Use Top Movers</h2>
    <p>Start with the role, not the arrow. A riser whose snaps and targets climbed is a
    real move; a riser who gained only on touchdowns is a selling window. A faller who
    kept his role is a buying window, not an automatic sell: the dip is the price, not
    the player. Use the <a href="/trade">BR Fantasy Trade Calculator</a> to turn this intel
    into winning trades in your redraft league.</p>
  </div>
{_top_movers_editorial_redraft_html()}
"""
    else:
        _why_section = f"""
  <div class="rf-seo-content">
    <h2>Why Do Dynasty Values Change?</h2>
    <p>Dynasty trade values shift based on real transaction data from thousands of leagues,
    injury reports, depth chart changes, and model updates. Big risers typically follow
    breakout performances or positive depth chart news; big fallers often reflect injuries
    or increased competition.</p>

    <h2>How to Use Top Movers</h2>
    <p>Start with the role, not the arrow. A riser whose snaps and targets climbed is a
    real move; a riser who gained only on touchdowns is a selling window. A faller who
    kept his role is a buying window, not an automatic sell: the dip is the price, not
    the player. Use the <a href="/trade">BR Fantasy Trade Calculator</a> to turn this intel
    into winning trades in your dynasty league.</p>
  </div>
{_TOP_MOVERS_EDITORIAL_HTML}
"""

    return f"""
<div class="rf-page">
  <div class="rf-hero">
    <h1 class="rf-title">{_fmt_word} Fantasy Football Top Movers</h1>
    <p class="rf-updated"><span class="rf-updated-dot"></span>Updated {html.escape(date_str)} · refreshed daily</p>
    {_window_note}
    {toggle_html}
    {fmt_toggle_html}
  </div>

  <div class="rf-grid">
    <div class="rf-col">
      <h2 class="rf-col-title rf-col-title-up">
        <i class="fa-solid fa-arrow-trend-up"></i> Top Risers
      </h2>
      <div class="rf-list">{risers_html}</div>
    </div>
    <div class="rf-col">
      <h2 class="rf-col-title rf-col-title-down">
        <i class="fa-solid fa-arrow-trend-down"></i> Top Fallers
      </h2>
      <div class="rf-list">{fallers_html}</div>
    </div>
  </div>

<div id="rfWhy">{_why_section}</div>
  <div class="static-section" style="max-width:860px;margin:24px auto 0;text-align:center;">
    <a href="/auth/login" style="display:inline-block;padding:12px 28px;border-radius:8px;background:var(--accent);color:#fff;font-size:15px;font-weight:700;text-decoration:none;">Connect your league to track movers on your roster</a>
    <p style="font-size:12px;color:var(--text-muted);margin-top:8px;">Free for your first league</p>
  </div>
</div>
""" + _TOP_MOVERS_SWAP_SCRIPT


# ── Position analysis ─────────────────────────────────────────────────────────
# Unique editorial copy per position so /rankings/dynasty-{qb,rb,wr,te} are not
# near-duplicate templates (a thin-content signal). Rendered above the table.
# Evergreen framing -- no player names or numbers that would age out.

_POSITION_ANALYSIS = {
    "QB": (
        "How to read dynasty QB value",
        "<p>Quarterback is the position where your league format matters most. In "
        "<strong>Superflex and 2QB leagues</strong>, where you can start two passers, "
        "quality quarterbacks are the most valuable assets in dynasty - the "
        "position is scarce and the points are enormous. In standard "
        "<strong>1QB leagues</strong> the calculus flips: you only need one, streaming is "
        "viable, and paying a premium for an elite passer is often a luxury rather than a "
        "necessity.</p>"
        "<p>Age curves are also gentler here than anywhere else on the field. Quarterbacks "
        "routinely produce into their mid-30s, so a proven starter holds dynasty value for "
        "far longer than a running back of the same age. That durability is why young, "
        "ascending quarterbacks with rushing upside command the highest prices: rushing "
        "production raises their weekly floor and stacks on top of passing points. When you "
        "read the values below, weight the format toggle first, then reward mobility and a "
        "secure starting job.</p>"
    ),
    "RB": (
        "How to read dynasty RB value",
        "<p>Running back is the most volatile asset in dynasty, because the position ages "
        "out first. Most backs peak in their early-to-mid 20s and can fall off sharply by "
        "their late 20s, so you're renting production rather than banking it. That's why the "
        "market pays enormous premiums for young, three-down workhorses who project to hold "
        "a bell-cow role - volume is king, and secure volume is rare.</p>"
        "<p>Receiving work is the tell that separates a durable dynasty RB from a "
        "replaceable one. A back who catches passes keeps scoring even when his team trails "
        "and the game turns pass-heavy - exactly the script in which a pure early-down "
        "runner disappears. The classic trap is the aging veteran coming off a monster year: "
        "his redraft rank looks great, but his dynasty window is short and the committee "
        "behind him is one draft pick away. If you're rebuilding, that veteran is your sell.</p>"
    ),
    "WR": (
        "How to read dynasty WR value",
        "<p>Wide receiver is the backbone of most dynasty rosters. Receivers take a year or "
        "two to develop but then hold value longer than any skill position except "
        "quarterback, often producing into their early 30s. That combination - long "
        "shelf life plus every-week target volume - makes ascending young receivers the "
        "safest premium assets in the format.</p>"
        "<p>The signal to trust is opportunity: target share and air yards tell you how "
        "central a receiver is to his offense, and they stabilize faster than touchdowns, "
        "which bounce around year to year. A young wideout locked into a heavy target role is "
        "worth more than an older one with a gaudy but touchdown-driven stat line. When you "
        "scan the values below, favor secure volume and a clear path to the ball over last "
        "season's scoring, which often regresses.</p>"
    ),
    "TE": (
        "How to read dynasty TE value",
        "<p>Tight end is the position of scarcity. A small handful of every-week difference-"
        "makers sit far above a long, replaceable middle, so the value curve is steep at the "
        "top and flat thereafter. In <strong>TE Premium</strong> scoring, which awards extra "
        "points per reception, that top tier is worth even more and the gap widens further.</p>"
        "<p>Tight ends are also the slowest to develop - many don't break out until "
        "their third season - but the elite ones then hold value for years. That makes "
        "the position a patience game: if you don't roster one of the difference-makers, "
        "chasing the muddled middle rarely pays, and streaming is often the smarter play. When "
        "you read the values below, decide first whether you're buying into the scarce top "
        "tier or punting the position, because the middle offers little edge either way.</p>"
    ),
    None: (
        "How dynasty rankings work",
        "<p>These rankings estimate <strong>trade value</strong>: what the rest of your "
        "league would give up to acquire a player, not how many points he'll score this week. "
        "That's why they never match a redraft list - dynasty prices in age, long-term "
        "outlook, and the runway a player has left. A younger ascending player will often "
        "out-rank an older one who scores more today.</p>"
        "<p>Values blend consensus market data from real dynasty trades with recent usage, "
        "the positional aging curve, and each player's situation, and they refresh daily. Use "
        'the position tabs above for a deeper read on each spot, keep the '
        '<a href="/guides/dynasty-trade-value">trade-value guide</a> handy, and take any deal '
        'to the free <a href="/trade">trade calculator</a> to see the net value.</p>'
    ),
}


# ── AdSense Tier 3: rankings methodology + per-position depth ────────────────
# A shared methodology section shown on all five rankings pages, plus a
# distinct second section per position so the five near-identical templates
# carry genuinely different editorial. Rendered below the table by
# build_rankings_hub_body. No em dashes (site rule).

_RANKINGS_METHODOLOGY_HTML = (
    '<section class="rnk-analysis" data-tier3="rankings-methodology">'
    '<h2 class="rnk-analysis-title">How these rankings are built</h2>'
    "<p>These rankings are the trade value chart organized by position. Every player "
    "carries one dynasty value on a shared scale, built by blending real dynasty trade "
    "data and market prices with recent production, opportunity metrics and positional "
    "age curves. A ranking here is a statement about price: what the rest of your league "
    "would give up to acquire the player, given his age, his role and the years of "
    "production he has left. It is not a projection of next week and it is not a redraft "
    "list, which is why a younger player with a secure role can sit above an older "
    "player who scores more right now.</p>"
    "<p>Values are recalculated daily. One game moves a price a little. A sustained "
    "change in role, in snap share, target share or backfield share, moves it a lot, "
    "because opportunity is what the market is really buying. Age curves are position "
    "specific: running backs are discounted earliest, receivers hold value into their "
    "early thirties, quarterbacks last longest of all, and tight ends develop slowly "
    "before they settle. Use the format toggle before you read a single name. Superflex "
    "values price quarterbacks as the scarce weekly starters they are in that format, "
    "while 1QB values discount them because only one starts. Reading the wrong format "
    "is reading a different league.</p>"
    "<p>Finally, read tiers before ranks. The gap between rank 4 and rank 5 can be a "
    "cliff, while the gap between rank 14 and rank 24 can be a gentle slope. The rank "
    "is the order. The value is the distance, and the distance is what a trade has to "
    "respect.</p>"
    "</section>"
)

_POSITION_TIER3 = {
    "QB": (
        "Quarterbacks: scarcity, the Superflex premium and the cornerstone question",
        "<p>No position swings more between formats than quarterback, and the swing is "
        "pure scarcity. A twelve team Superflex league can start twenty four passers a "
        "week, but only thirty two quarterbacks hold NFL starting jobs, and several of "
        "those jobs are shaky. That squeezes the supply of startable passers until even "
        "an average starter carries the price of a good receiver. In 1QB the squeeze "
        "disappears. Twelve starters are needed, the thirteenth passer scores close to "
        "the tenth, and the position becomes streamable week to week.</p>"
        "<p>The roster decision follows from the format. In Superflex, build around "
        "cornerstones: young starters with secure jobs and rushing upside, and hold a "
        "third startable passer as insurance, because one injury can turn a contender "
        "into a team flexing a backup. In 1QB, rent the position instead. Stream "
        "matchups, keep one steady starter, and spend your real capital at running "
        "back, receiver and tight end, where the weekly edge is harder to replace.</p>",
    ),
    "RB": (
        "Running backs: the aging cliff, workload and handcuff value",
        "<p>Running back value rests on workload, and workload rests on a short clock. "
        "Carries plus targets tell you the size of the role, and the role is the asset. "
        "A back earning most of his team backfield touches has a floor that efficiency "
        "alone never provides. But the same position hits the aging cliff first: backs "
        "who peak in their early and middle twenties often decline sharply by their "
        "late twenties, so every season of elite workload spends part of the asset you "
        "are holding. Price that honestly. A twenty seven year old workhorse can be the "
        "right buy for a contender and the wrong buy for a rebuilder at the exact same "
        "number.</p>"
        "<p>Handcuffs deserve their own line in your thinking. The backup behind an "
        "injury prone or heavily used starter is cheap insurance during the season and "
        "instant value the week the starter misses, which makes him worth more to the "
        "manager who owns the starter than to anyone else in the league.</p>",
    ),
    "WR": (
        "Wide receivers: longevity and why target share is the sticky signal",
        "<p>Receivers are where dynasty value compounds. The position develops over a "
        "season or two, peaks later than running back and holds value into the early "
        "thirties, so a receiver who hits gives you more prime seasons per acquisition "
        "than almost any other asset. That longevity is why rebuilds are built on "
        "receivers first, and why contenders can buy a receiver without renting a one "
        "year window that closes before the rest of the roster is ready.</p>"
        "<p>The signal to trust is target share. Targets are a coaching decision, and "
        "coaching decisions repeat: a receiver earning a quarter of his team targets "
        "owns a role, not a hot streak. Touchdowns, by contrast, swing wildly on "
        "similar volume. A receiver scoring on a small share is a sell candidate "
        "dressed as a breakout, while a receiver with a rising share and quiet box "
        "scores is often the cheapest ascending asset in the format. Air yards and "
        "route share confirm the role is real and downfield, not a collection of "
        "screens near the line.</p>",
    ),
    "TE": (
        "Tight ends: the elite tier, the wasteland and TE premium",
        "<p>Tight end value is a cliff with a long flat plain behind it. A small elite "
        "tier scores like a top receiver and creates a weekly advantage almost no "
        "opponent can match. Behind that tier sit dozens of tight ends separated by a "
        "catch or two a week, and chasing order inside that group buys you almost "
        "nothing. That shape drives the strategy. Either pay for the scarce tier, "
        "where the advantage is real, or punt the position, stream the best matchup "
        "from the flat group and spend the saved capital where tiers actually "
        "separate rosters.</p>"
        "<p>TE premium scoring changes the math at the top only. The extra points per "
        "reception compound for a tight end catching eighty passes and barely register "
        "for one catching forty, so premium formats widen the elite gap without "
        "rescuing the middle. Patience matters too: tight ends often need two or "
        "three seasons before the role and the production arrive together, which "
        "makes a young tight end a rebuild asset long before he is a weekly starter.</p>",
    ),
    None: (
        "Overall rankings: positional scarcity and why cross position value exists",
        "<p>An overall list only works because every player is priced on one scale, "
        "and that scale is set by scarcity, not by raw points. The highest scoring "
        "player is not automatically the most valuable: value asks how hard the "
        "player is to replace. A startable Superflex quarterback is scarce because "
        "the supply of NFL starters is fixed. An elite tight end is scarce because "
        "only a handful exist. A productive running back on an expiring age curve is "
        "less scarce than he looks, because the next committee back is always "
        "arriving to take a share of the work.</p>"
        "<p>Read the overall board for tier breaks. Within a tier, players are close "
        "substitutes and roster need decides between them. Across a tier break, the "
        "higher player costs real extra capital, and a fair cross position trade has "
        "to pay it. That is what makes two for one offers gradeable at all: add the "
        "values, respect the tiers, and remember that consolidation favors the side "
        "getting the best player, because starting spots are limited and stars are "
        "the hardest assets in the format to replace.</p>",
    ),
}


def _rankings_tier3_html(pos_filter: str | None) -> str:
    entry = _POSITION_TIER3.get(pos_filter) or _POSITION_TIER3.get(None)
    heading, prose = entry
    key = pos_filter or "ALL"
    unique = (
        f'<section class="rnk-analysis" data-tier3="rankings-unique-{key}">'
        f'<h2 class="rnk-analysis-title">{html.escape(heading)}</h2>'
        f"{prose}"
        "</section>"
    )
    return _RANKINGS_METHODOLOGY_HTML + unique


def _position_analysis_html(pos_filter: str | None) -> str:
    entry = _POSITION_ANALYSIS.get(pos_filter) or _POSITION_ANALYSIS.get(None)
    heading, prose = entry
    return (
        '<section class="rnk-analysis">'
        f'<h2 class="rnk-analysis-title">{html.escape(heading)}</h2>'
        f'{prose}'
        "</section>"
    )


# ── Rankings Hub ──────────────────────────────────────────────────────────────

# Signed-out league conversion block: a full-width row inside the board,
# between rank 5 and rank 6, rendered only when the route passes a
# sign-in href (guests only; signed-in readers never get it). The row's
# first cell carries a colspan, so the generic table sorter treats it as
# a pinned divider and the block stays put when columns are re-sorted.
# Dismissal is session-scoped (sessionStorage) and reversible: hiding the
# block reveals an Undo row (site rule: dismissible needs Undo).
# The script carries data-br-rerun: it is a self-contained IIFE with no
# top-level let/const, so the guest lite swapper (lite_nav.js) may
# re-execute it after a swap instead of refusing the rankings pages
# outright. The attribute is inert on a normal full load.
_RANKINGS_CTA_SCRIPT = """
<script data-br-rerun>
(function () {
  var KEY = 'br_rnk_cta_dismissed';
  var row = document.querySelector('.rnk-cta-row');
  if (!row) return;
  var undoRow = document.querySelector('.rnk-cta-undo-row');
  function isDismissed() {
    try { return sessionStorage.getItem(KEY) === '1'; } catch (e) { return false; }
  }
  if (isDismissed()) row.style.display = 'none';
  var dismissBtn = row.querySelector('.rnk-cta-dismiss');
  if (dismissBtn) {
    dismissBtn.addEventListener('click', function () {
      try { sessionStorage.setItem(KEY, '1'); } catch (e) {}
      row.style.display = 'none';
      if (undoRow) undoRow.hidden = false;
    });
  }
  if (undoRow) {
    var undoBtn = undoRow.querySelector('.rnk-cta-undo-btn');
    if (undoBtn) {
      undoBtn.addEventListener('click', function () {
        try { sessionStorage.removeItem(KEY); } catch (e) {}
        undoRow.hidden = true;
        row.style.display = '';
      });
    }
  }
})();
</script>
"""


def _rankings_league_cta_rows(colspan: int, signin_href: str) -> str:
    """The conversion block row plus its hidden Undo row, spanning the
    full board width (``colspan`` = the board's column count)."""
    href = html.escape(signin_href, quote=True)
    return (
        '<tr class="rnk-cta-row">'
        f'<td class="rnk-cta-cell" colspan="{colspan}">'
        '<div class="rnk-cta-panel">'
        '<button type="button" class="rnk-cta-dismiss" aria-label="Dismiss">&times;</button>'
        '<div class="rnk-cta-copy">'
        '<p class="rnk-cta-title">These rankings, through your league</p>'
        '<p class="rnk-cta-sub">Link your league and this board becomes yours: '
        'your players highlighted, values set to your scoring, your trade '
        'targets flagged.</p>'
        '</div>'
        '<div class="rnk-cta-action">'
        f'<a class="rnk-cta-btn" href="{href}">Link your league</a>'
        '<p class="rnk-cta-note">Free. Sign in with Google, pick your league, '
        'land right back here.</p>'
        '</div>'
        '</div>'
        '</td>'
        '</tr>'
        '<tr class="rnk-cta-undo-row" hidden>'
        f'<td class="rnk-cta-undo-cell" colspan="{colspan}">'
        '<span>League banner hidden for this session.</span>'
        '<button type="button" class="rnk-cta-undo-btn">Undo</button>'
        '</td>'
        '</tr>'
    )


# Rows rendered on the default rankings-hub view. The full board (264+
# players overall) made the page ~291KB; the server still sorts the FULL
# dataset before truncating, so the top 100 is correct for either format,
# and every remaining row is one click away on the crawlable ?show=all
# view (which the position/format nav links preserve once active).
_HUB_PAGE_SIZE = 100


def build_rankings_hub_body(
    value_table: list[dict],
    position: str | None = None,
    as_of_date: str | None = None,
    format: str | None = None,
    show_all: bool = False,
    cta_signin_href: str | None = None,
) -> str:
    """Dynasty rankings hub page, optionally filtered to a single position.

    ``format`` is ``1qb`` (the default: 1QB is the site's canonical
    dynasty basis, matching the trade value chart, player pages and
    the trade calculator's guest default), ``sf`` for a Superflex
    sort, or None for the default. Both value columns always render,
    with the sorting column first.

    ``show_all`` renders every row; the default view renders the top
    ``_HUB_PAGE_SIZE`` rows plus a "Show all" link to the full view.

    Deliberately no role job labels here (unlike the ROS hub below):
    dynasty value is a multi-year asset price, and a current-season
    job label would mislead on this surface.
    """
    from dashboard_services.pages.player_page import slugify

    date_str   = as_of_date or datetime.now().strftime("%B %d, %Y")
    pos_filter = (position or "").upper() if position else None

    rows = [
        r for r in value_table
        if (r.get("position") or "").upper() not in ("PICK", "K", "DEF")
        and float(r.get("value") or 0) > 0
        and (not pos_filter or (r.get("position") or "").upper() == pos_filter)
    ]
    fmt = (format or "1qb").strip().lower()
    if fmt not in ("sf", "1qb"):
        fmt = "1qb"
    sort_key = "sf_value" if fmt == "sf" else "value"
    rows.sort(key=lambda r: float(r.get(sort_key) or 0), reverse=True)

    fmt_word = "Superflex" if fmt == "sf" else "1QB"
    # One meta line, but it still states the sort format and the full-date
    # freshness stamp (the 2026-11-13 subtitle contract).
    subtitle = f"Ranked in {fmt_word} order. Last updated {date_str}"
    if pos_filter:
        title    = f"Dynasty {pos_filter} Rankings {datetime.now().year}"
    else:
        title    = f"Dynasty Fantasy Football Rankings {datetime.now().year}"

    pos_nav_html = _dynasty_pos_nav_html(pos_filter, fmt, show_all)
    _base_path = (f"/rankings/dynasty-{pos_filter.lower()}" if pos_filter else "/rankings/dynasty")
    _show_qs = "&show=all" if show_all else ""
    fmt_nav = (
        f'<div class="rnk-pos-nav" style="margin-top:8px">'
        f'<a class="rnk-nav-btn{" rnk-nav-btn-active" if fmt=="sf" else ""}" href="{_base_path}?format=sf{_show_qs}">Superflex</a>'
        f'<a class="rnk-nav-btn{" rnk-nav-btn-active" if fmt=="1qb" else ""}" href="{_base_path}?format=1qb{_show_qs}">1QB</a>'
        f'</div>'
    )

    total_rows = len(rows)
    visible_rows = rows if show_all else rows[:_HUB_PAGE_SIZE]
    if total_rows > _HUB_PAGE_SIZE:
        if show_all:
            show_toggle = (
                f'<div class="rnk-pos-nav" style="margin-top:16px">'
                f'<a class="rnk-nav-btn" href="{_base_path}?format={fmt}">Show top {_HUB_PAGE_SIZE}</a>'
                f'</div>'
            )
        else:
            show_toggle = (
                f'<p style="text-align:center;color:var(--text-muted);font-size:13px;margin:16px 0 0;">'
                f'Showing the top {_HUB_PAGE_SIZE} of {total_rows} players.</p>'
                f'<div class="rnk-pos-nav" style="margin-top:10px">'
                f'<a class="rnk-nav-btn" href="{_base_path}?format={fmt}&show=all">Show all {total_rows} players</a>'
                f'</div>'
            )
    else:
        show_toggle = ""

    table_rows = ""
    cta_inserted = False
    for rank, row in enumerate(visible_rows, 1):
        name   = row.get("name") or "Unknown"
        pos    = (row.get("position") or "").upper()
        team   = row.get("team") or ""
        age    = row.get("age")
        val    = float(row.get("value") or 0)
        sf_val = float(row.get("sf_value") or 0)
        change = row.get("rank_change_7d")
        slug   = slugify(name)

        pos_badge = (
            "" if pos_filter
            else f'<span class="rnk-pos-badge" style="background:{_pc(pos)};">{html.escape(pos)}</span>'
        )

        # The value column the board is sorted by comes FIRST: a fixed
        # 1QB-then-SF order printed the non-sorting column first under
        # an SF sort, so the #1 row showed a lower first value than #2
        # and the table read as mis-sorted.
        _cell_1qb = (
            f'<td class="rnk-val{" rnk-val-primary" if fmt=="1qb" else ""}" '
            f'style="color:{_val_color(val)};">{val:.0f}</td>'
        )
        _cell_sf = (
            f'<td class="rnk-val{" rnk-val-primary" if fmt=="sf" else ""}" '
            f'style="color:{_val_color(sf_val)};">{sf_val:.0f}</td>'
        )
        _val_cells = (_cell_sf + _cell_1qb) if fmt == "sf" else (_cell_1qb + _cell_sf)

        table_rows += (
            f'<tr>'
            f'<td class="rnk-rank">{rank}</td>'
            f'<td class="rnk-name-cell" data-sort-value="{html.escape(name, quote=True)}">'
            f'{pos_badge}'

            f'<a class="rnk-player-link" href="/player/{slug}/trade-value">{html.escape(name)}</a>'
            f'<span class="rnk-team">{html.escape(team)}</span>'
            f'</td>'
            f'{_val_cells}'
            f'<td class="rnk-age">{age or "-"}</td>'
            f'<td data-sort-value="{int(change) if change else 0}">{_rank_arrow(change)}</td>'
            f'</tr>'
        )
        if rank == 5 and cta_signin_href and len(visible_rows) > 5:
            table_rows += _rankings_league_cta_rows(6, cta_signin_href)
            cta_inserted = True

    # ItemList JSON-LD for SEO: top 50 ranked players with positions
    import json as _json
    _items = []
    for _rank, _row in enumerate(rows[:50], 1):
        _items.append(
            '{{"@type":"ListItem","position":{},"item":{{"@type":"Person","name":"{}","jobTitle":"{}"}}}}'.format(
                _rank,
                _json.dumps(str(_row.get("name") or "Unknown"))[1:-1].replace('"', '\\"'),
                str(_row.get("position") or "").upper(),
            )
        )
    json_ld = (
        '{"@context":"https://schema.org","@type":"ItemList",'
        '"name":"' + html.escape(title, quote=True).replace('"', '\\"') + '",'
        '"itemListElement":[' + ",".join(_items) + "]}"
    )

    return f"""
<div class="rnk-page">
  <div class="rnk-hero">
    <h1 class="rnk-title">{html.escape(title)}</h1>
    <p class="rnk-subtitle">{html.escape(subtitle)}</p>
  </div>

  {pos_nav_html}
  {fmt_nav}

  {_position_analysis_html(pos_filter)}

  <div class="rnk-table-wrap">
    <table class="rnk-table" data-sortable>
      <thead>
        <tr>
          <th class="rnk-rank">#</th>
          <th class="rnk-player">Player</th>
          <th class="rnk-val">{"SF" if fmt == "sf" else "1QB"}</th>
          <th class="rnk-val">{"1QB" if fmt == "sf" else "SF"}</th>
          <th class="rnk-age">Age</th>
          <th>7d</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>
  {show_toggle}
  {_rankings_tier3_html(pos_filter)}
  <div class="static-section" style="max-width:860px;margin:24px auto 0;text-align:center;">
    <a href="/auth/login" style="display:inline-block;padding:12px 28px;border-radius:8px;background:var(--accent);color:#fff;font-size:15px;font-weight:700;text-decoration:none;">Connect your league to see rankings for your roster</a>
    <p style="font-size:12px;color:var(--text-muted);margin-top:8px;">Free for your first league</p>
  </div>
  <script type="application/ld+json">
  {json_ld}
  </script>
  {_RANKINGS_CTA_SCRIPT if cta_inserted else ""}
</div>
"""


# ── Rest-of-season rankings (public) ────────────────────────────────────────
# Read-only snapshots of the same ROS compute that powers the /players ROS
# mode (utils/ros_rankings.py): no separate numbers path. Defaults stated on
# the page: full PPR scoring, 12-team 1QB replacement level for the overall
# order. Position pages order by the ROS factor model within the position.

_WEEK_COUNT_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
    12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen",
}


def _ros_window_span(start_week, end_week) -> str:
    """Explainer span for the ROS window the header names: "the next
    three weeks" for a Weeks 15-17 window, "the rest of the season"
    when the payload carries no start week. Derived from the same
    window dict the subtitle prints, so the copy can never drift from
    the board again (it read "four weeks" into a three-week window
    once the season reached Week 15)."""
    try:
        start = int(start_week)
        end = int(end_week)
    except (TypeError, ValueError):
        return "the rest of the season"
    n = end - start + 1
    if n < 1:
        return "the rest of the season"
    word = _WEEK_COUNT_WORDS.get(n, str(n))
    return f"the next {word} week" + ("" if n == 1 else "s")


_ROS_ANALYSIS = {
    None: (
        "How ROS rankings work",
        "<p>Rest-of-season rankings answer a different question than dynasty "
        "values or weekly start/sit calls: who helps your lineup most from "
        "now through Week 17? The board is ordered by each player's "
        "projected points per game over {span}. Recent form, "
        "role trend, the remaining schedule, consistency, and his offense "
        "feed that projection. Expected games is information only: it is "
        "shown on the board and never moves the order, so a better per-game "
        "player no longer sits below a lesser one just because his bye is "
        "still ahead of him. The board is a plain ranked list: no per-game "
        "number and no value is displayed, the order is the ranking. The "
        "Games column (Exp. Games) is expected games over the "
        "rest of the season: each player's remaining scheduled games "
        "weighted by his availability rate, so it can be fractional.</p>"
        "<p>Within each position, the overall list follows the positional "
        "ranking, so a player never sits below a "
        "same-position player he outranks on his position page. Only "
        "players with a real role are ranked: at "
        "least three games played, and either their team's top option at the "
        "position or a workload that clears the position's volume bar. A "
        "player on injured reserve whose return falls inside the window "
        "stays ranked; "
        "season-ending injuries are left off. The "
        "Sched column is the strength of the remaining schedule (1 is the "
        "softest run left); it feeds the projection at a small weight, as "
        "context the per-game rate does not fully carry. The Stretch "
        "and Playoff windows rank the same players over just those weeks, "
        "so a player's rank can move between windows.</p>"
    ),
    "QB": (
        "ROS QB rankings",
        "<p>Quarterback is the one position where the model blends the "
        "forward projection with what a passer has actually done: 40% "
        "projection, 30% last-four-games form, and 30% season-long scoring. "
        "Weekly quarterback projections are the noisiest on the board, and a "
        "passer's recent form carries real signal about his offense's shape "
        "that a projection alone smooths away.</p>"
        "<p>Games left is information only and never an ordering input: the "
        "order comes from the per-game blend, recent form, and the remaining "
        "schedule. Use the Exp. Games column for the total picture when you "
        "make start/sit and trade calls from here in.</p>"
    ),
    "RB": (
        "ROS RB rankings",
        "<p>Running back rest-of-season value is a volume bet. The "
        "per-game rate at this position is the forward projection alone, "
        "because a back's projected workload already reflects his recent "
        "form. What separates the top of the board is that projection: "
        "role trend and recent form feed it, and expected games is "
        "information only, so a workhorse with seven games left no longer "
        "laps a better back with five on games alone.</p>"
        "<p>The role gate does the quality control. A back needs his team's "
        "top rushing role or roughly twelve touches a game to appear here, "
        "so one-week injury fill-ins and goal-line vultures do not crowd "
        "out the backs who will actually carry your playoff run.</p>"
    ),
    "WR": (
        "ROS WR rankings",
        "<p>Wide receiver is the deepest position on the board. With this "
        "many startable receivers, the order leans on the per-game "
        "projection, with target trend and the remaining schedule feeding "
        "it: a full slate ahead is information only, and it no longer "
        "buries the better receiver whose bye is still to come.</p>"
        "<p>Eligibility requires a real target diet: a team's top receiver, "
        "or about five and a half targets a game. That keeps the board "
        "honest about the difference between a receiver producing on "
        "sustained volume and one living on two long touchdowns. When two "
        "receivers sit close, the Sched column shows who has the "
        "softer run of secondaries left.</p>"
    ),
    "TE": (
        "ROS TE rankings",
        "<p>Tight end is where rest-of-season totals and per-game rates "
        "diverge the most. The position is so thin past the first few names "
        "that the order leads with the per-game rate alone: expected games "
        "is information only and never adjusts it, so an elite rate "
        "is not buried by a two-game edge in games left, and the per-game "
        "gap between the top tier and the streaming pool "
        "is the largest on the board.</p>"
        "<p>The gate is a target floor: a team's top tight end, or about "
        "five and a half targets a game. Touchdown-dependent names without "
        "the weekly volume do not make the board, because a scoring drought "
        "at this position is how playoff lineups die quietly.</p>"
    ),
    "DEF": (
        "ROS DEF rankings",
        "<p>Defense is a streaming position, and this board is built for "
        "the claim, not the season. The order is each defense's projected "
        "points per game over the remaining window, and the weekly "
        "projections already price the opponent in, so the defense facing "
        "the weakest offense left rises on the number itself. Expected "
        "games is information only and never moves the order.</p>"
        "<p>Every team's defense is ranked, so the board doubles as the "
        "Week 17 claim list: if you are setting a defense pair for the "
        "final, work from the top of this list down and check the Exp. "
        "Games column for a bye that lands inside your window.</p>"
    ),
    "K": (
        "ROS K rankings",
        "<p>Kicker is the other streaming slot. The order is each "
        "kicker's projected points per game over the remaining window: "
        "the weekly projections already price his offense, his opponent "
        "and his stadium into that number, so the board is the claim "
        "order, not a talent ranking. Expected games is information "
        "only and never moves the order.</p>"
        "<p>Only kickers holding a real job appear here: a kicker needs "
        "played games this season and a live projection for the weeks "
        "left, so a backup or a kicker who lost his job does not take a "
        "slot from one you can actually start.</p>"
    ),
}


# No-bye prose for the analysis block, keyed like _ROS_ANALYSIS. The
# base DEF prose tells readers to check Exp. Games for a bye inside
# the window; in a window with no bye left that check can never find
# anything, so the whole entry is swapped when the board's window has
# no bye in it.
_ROS_ANALYSIS_NO_BYE = {
    "DEF": (
        "ROS DEF rankings",
        "<p>Defense is a streaming position, and this board is built for "
        "the claim, not the season. The order is each defense's projected "
        "points per game over the remaining window, and the weekly "
        "projections already price the opponent in, so the defense facing "
        "the weakest offense left rises on the number itself. Expected "
        "games is information only and never moves the order.</p>"
        "<p>Every team's defense is ranked, so the board doubles as the "
        "claim list for the weeks left: if you are setting a defense pair "
        "for the final, work from the top of this list down. No team has "
        "a bye in this window, so every defense plays every week that is "
        "left and Exp. Games is the same across the board: the order and "
        "the matchups behind it are the whole decision.</p>"
    ),
}


def _ros_analysis_html(pos_filter: str | None,
                       span: str = "the rest of the season",
                       window_has_bye: bool = True) -> str:
    # Collapsed by default behind a native <details> dropdown (Kaedon,
    # 2026-11-20): the explainer no longer pushes the board below the fold.
    # The prose stays in the HTML (inside the closed details) for SEO, and
    # no "optional read" style label is rendered anywhere.
    if not window_has_bye and pos_filter in _ROS_ANALYSIS_NO_BYE:
        entry = _ROS_ANALYSIS_NO_BYE[pos_filter]
    else:
        entry = _ROS_ANALYSIS.get(pos_filter) or _ROS_ANALYSIS.get(None)
    heading, prose = entry
    prose = prose.replace("{span}", span)
    return (
        '<details class="rnk-analysis rnk-analysis-details">'
        '<summary class="rnk-analysis-summary">'
        f'<span class="rnk-analysis-title">{html.escape(heading)}</span>'
        '<span class="rnk-analysis-chevron" aria-hidden="true"></span>'
        "</summary>"
        f'<div class="rnk-analysis-body">{prose}</div>'
        "</details>"
    )


def _ros_how_to_use_html(span: str = "the rest of the season",
                         position: str | None = None,
                         window_has_bye: bool = True) -> str:
    """Below-the-table ROS explainer + FAQ (AdSense content depth, 2026-12-10).

    Per-position since 2026-12-24: the original block was word-for-word
    identical on all seven ROS pages, which read as scaled duplicate
    content. Each position now carries its own how-to prose and its own
    FAQ answers, written for the decision that position actually poses
    over the remaining window. Server-rendered in the initial HTML and
    placed UNDER the table on purpose: the board stays the first thing
    on the page (Kaedon, 2026-11-20). Shared truths stay shared in
    substance, never in wording: the order is projected points per game
    over ``span``, games left and the bye are information only and never
    an ordering input, and no per-game number is displayed, so rank gaps
    are not point gaps and close ranks are one tier. Exception
    (Kaedon, 2026-12-28): the DEF and K boards print their Proj. PPG
    column, since it is the only number that separates their rows.

    When ``window_has_bye`` is False, the DEF/K paragraphs that advise
    playing around a bye inside the window are swapped for the no-bye
    versions in _ROS_HOW_TO_NO_BYE: bye advice for a window that
    contains no bye week is advice nobody can follow.
    """
    pos = (position or "").upper() or None
    blocks = _ROS_HOW_TO_USE.get(pos) or _ROS_HOW_TO_USE[None]
    intro_paras = list(blocks["intro"])
    faq_pairs = list(blocks["faq"])
    if not window_has_bye and pos in _ROS_HOW_TO_NO_BYE:
        _nb = _ROS_HOW_TO_NO_BYE[pos]
        for _i, _text in (_nb.get("intro") or {}).items():
            if 0 <= _i < len(intro_paras):
                intro_paras[_i] = _text
        for _i, _pair in (_nb.get("faq") or {}).items():
            if 0 <= _i < len(faq_pairs):
                faq_pairs[_i] = _pair
    intro = "".join(
        f"<p>{para.replace('{span}', span)}</p>" for para in intro_paras)
    faq = "".join(
        f"<p><strong>{q}</strong><br>{a.replace('{span}', span)}</p>"
        for q, a in faq_pairs)
    return f"""
  <div class="static-section" style="margin:28px 0 0;text-align:left;">
    <h2 class="static-section-title">How to use these ROS rankings</h2>
    {intro}
    <h2 class="static-section-title">ROS rankings FAQ</h2>
    {faq}
  </div>
"""


# Per-position below-the-table copy for the ROS boards. Every entry is
# original prose for that position (2026-12-24 de-duplication); no two
# pages share a paragraph. No em dashes (site rule).
_ROS_HOW_TO_USE = {
    None: {
        "intro": [
            "These rankings are ordered by each player's projected points "
            "<strong>per game</strong> over {span}, and that projection "
            "leads the order. A player is not dropped below a lesser per-game player "
            "because his bye is still ahead of him or because he has fewer games "
            "left: expected games and the bye are information shown on the board, "
            "never an ordering input. The per-game number itself is not displayed: "
            "the order is the ranking, and a rank gap is not a point gap. Two "
            "players can be ten ranks apart and nearly tied, or two ranks apart "
            "and a full tier apart.",
            "Treat close ranks as the same tier. Inside a tier, decide on schedule, "
            "health, and role trend instead of pretending the higher rank is the "
            "better player. When you price a rest-of-season deal, a small rank gap "
            "near the top can be worth less than a bigger one in the middle of the "
            "board, so ask whether the extra piece in the deal covers a real "
            "weekly edge across the weeks you will actually start him.",
            "Role moves a player here before the box score does. Snaps and targets "
            "rising over three weeks will lift a player up this board ahead of a rival "
            "whose one huge yardage game changed nothing about his job, because the "
            "huge game is an outcome and the role is the thing that repeats. The "
            "reverse holds too: a starter whose usage is quietly shrinking slides "
            "before his points do. If you are choosing between two names on this page, "
            "the one whose last three weeks of usage point up is usually the one the "
            "board is about to agree with.",
        ],
        "faq": [
            ("Why is a player with fewer games left ranked above one with more?",
             "Because the order is per game. Games left change a player's total, not his "
             "weekly value to your lineup, and the board ranks the weekly value. Use "
             "the Exp. Games column when you need the total picture, for example when "
             "a playoff bye week makes one player's missing week free."),
            ("How close is close enough to call it a tie?",
             "Treat players a few ranks apart as one tier unless the board separates "
             "them by a wide margin. At close range the schedule, the injury report, "
             "and the role trend are bigger than the projection gap, and they are the "
             "tiebreakers the board itself would use next."),
            ("Should I trade the higher-ranked player for the lower one plus a piece?",
             "Only if the piece covers the weekly edge you are giving up. Rank gaps "
             "flatter deals: five ranks at the top of the board can be worth less than "
             "two ranks in the middle of it. Price the deal by the weeks you will "
             "actually start him, and ask whether the extra piece beats that."),
            ("A player's team is on bye this week. Does that change his rank?",
             "No. The bye is already public information, every manager faces the same "
             "calendar, and a one-week absence does not change what he is worth in the "
             "weeks he plays. It changes whether you can start him this week, which is "
             "a lineup question, not a ranking one."),
        ],
    },
    "QB": {
        "intro": [
            "Quarterback rest-of-season order blends the forward projection with what a "
            "passer has actually done lately: recent form and season scoring both feed "
            "the per-game rate, because weekly quarterback projections are the noisiest "
            "on the board and a passer's last month says real things about the shape of "
            "his offense. The order is still per game over {span}. Expected games and "
            "the bye sit on the board as information, and neither one moves a passer up "
            "or down.",
            "Format decides how to read the top of this list. In 1QB, the gap between "
            "the fifth and fifteenth quarterback is a few points a week, so this board "
            "is mostly a streaming map: work it week to week and spend nothing to climb "
            "it. In Superflex, the same names are scarce starters, the drop from the "
            "last startable passer to the waiver wire is the cliff that decides "
            "matchups, and holding two names from the top half of this board is a "
            "roster requirement, not a luxury.",
            "Rushing is the tiebreaker that lasts. A passer with a real rushing floor "
            "carries a weekly base that survives a bad passing matchup, which is why "
            "dual-threat quarterbacks hold their ranks through rough stretches that "
            "sink pocket passers with similar passing projections. When two passers sit "
            "close here, take the one whose legs travel.",
        ],
        "faq": [
            ("Why does recent form count so much for quarterbacks?",
             "Because a quarterback projection is a bet on his whole offense, and the "
             "last four games are the freshest evidence of what that offense is doing: "
             "play volume, red zone shape and how much of the scoring runs through the "
             "passer. The board blends that form in instead of trusting a season-long "
             "projection to notice a changed offense on its own."),
            ("Should I stream from this board or hold one starter?",
             "In 1QB, stream: hold the highest-ranked passer you own and play the "
             "matchup, using the Sched column to plan a week ahead. In Superflex, hold: "
             "a second startable quarterback is worth more on your bench than as trade "
             "bait, because his replacement level is the steepest drop on the board."),
            ("My quarterback's bye lands in the fantasy playoffs. Does his rank drop?",
             "No. The rank prices the weeks he plays. The bye is a lineup problem with "
             "a known date, solved by carrying a second passer for that one week, not "
             "a reason to sell the better player at a discount."),
            ("Is a rushing quarterback safer than a pocket passer with the same rank?",
             "Usually, yes. Rushing points do not depend on game script or receiver "
             "health, so the floor week to week is steadier. The ceiling still comes "
             "from passing volume, which is why the board prices both instead of "
             "crowning one style."),
        ],
    },
    "RB": {
        "intro": [
            "Running back rest-of-season value is a volume bet, and this board prices it "
            "that way: the per-game rate is the forward projection, and a back's projected "
            "workload already carries his recent form inside it. Expected games over "
            "{span} is information on the board, never an ordering input, so a workhorse "
            "with more games left no longer laps a better back on the calendar alone.",
            "The board is gated by role. A back needs his team's top rushing job or "
            "roughly twelve touches a game to appear here, so one-week injury fill-ins "
            "and goal-line specialists do not crowd out the backs who will actually "
            "carry a playoff run. That gate is the first thing to check when a name you "
            "expected is missing: his role, not his talent, kept him off.",
            "Late in the season, read this board as a touches market. Backfields split "
            "and consolidate on a few weeks of evidence, and the back whose share is "
            "climbing is the one whose projection is still catching up to his job. The "
            "back losing work to a rookie in December rarely gets it back, whatever his "
            "season-long rank says.",
        ],
        "faq": [
            ("Why is a back I started all year missing from this board?",
             "The role gate. If his touches have fallen under the threshold, or a "
             "teammate has taken the top rushing job, he no longer projects as a "
             "rest-of-season starter and the board says so honestly instead of ranking "
             "him on reputation."),
            ("Should I trade for the higher-ranked back if mine has more games left?",
             "Price it per game, the way the board does. More games left is a real "
             "tiebreaker for your total, but it does not close a per-game gap: a better "
             "back in five games outscores a lesser back in six whenever the weekly "
             "edge is bigger than the extra week."),
            ("How much should I pay for a handcuff this late?",
             "As insurance, not as a starter. A handcuff's value is the starter's role "
             "landing on your roster the week he misses, so he is worth the most to the "
             "manager who owns that starter, and worth a bench spot, not a headline "
             "piece in a trade."),
            ("Two backs are ranked close. What breaks the tie?",
             "Passing work and schedule. A back catching passes holds his floor in "
             "negative game scripts, and the Sched column shows whose remaining run of "
             "defenses is softer. Role trend over the last three weeks breaks whatever "
             "tie is left."),
        ],
    },
    "WR": {
        "intro": [
            "Receiver is the deepest position on this board, and depth changes what a "
            "rank means: the difference between the twentieth and fortieth receiver is "
            "smaller than at any other position, so tiers matter more than slots. The "
            "order is the per-game projection over {span}, with target trend and the "
            "remaining schedule feeding that projection. A full slate ahead is "
            "information only; it no longer buries the better receiver whose bye is "
            "still to come.",
            "Eligibility is a target diet: a team's top receiver, or about five and a "
            "half targets a game. That keeps the board honest about the difference "
            "between a receiver producing on sustained volume and one living on two "
            "long touchdowns. When you compare two names here, compare their targets "
            "first and their yardage second. Targets are the coaching decision that "
            "repeats; yardage is what the defense allowed that week.",
            "The receivers who climb this board in December are usually the ones whose "
            "role grew before their box scores did: a rookie earning more routes, a "
            "number two becoming the first read while the top option draws coverage. "
            "The board rewards that trend early, which is why a riser here deserves a "
            "second look before his price catches up.",
        ],
        "faq": [
            ("Why is a receiver with big yardage games ranked below a quieter one?",
             "Because the board prices the role, not the highlight. A receiver earning "
             "steady targets projects to keep producing; a receiver depending on long "
             "touchdowns needs the same luck again. Over the weeks left, volume is the "
             "safer bet, and the ranks say so."),
            ("What does the Sched column actually tell me at receiver?",
             "How soft the remaining secondaries are against receivers, as one rank. "
             "Inside a tier it is a real tiebreaker for start and sit calls. It does "
             "not move the order itself, because a great matchup cannot manufacture "
             "targets for a receiver without a role."),
            ("Should I start the higher-ranked receiver or the one with the better matchup?",
             "Start the role, then the matchup. A receiver with a secure target share "
             "in a hard matchup outprojects a fringe receiver in a soft one more often "
             "than the matchup talk suggests. Only inside the same tier does the "
             "matchup become the deciding vote."),
            ("A receiver's quarterback got hurt. How fast does his rank react?",
             "The projection reprices with the new quarterback's expected volume and "
             "efficiency, so the move lands as the evidence does: a small drop for a "
             "capable backup, a real one when the offense itself shrinks. Check his "
             "target share in the first game after the change before assuming the "
             "worst or the best."),
        ],
    },
    "TE": {
        "intro": [
            "Tight end is where per-game rate matters most, because the position falls "
            "off a cliff: past the first few names, the weekly difference between "
            "starters is a catch or two, and the streaming pool is never far behind. "
            "This board leads with the per-game rate over {span} alone. Expected games "
            "is information only and never adjusts the order, so an elite rate is not "
            "buried by another tight end's extra game.",
            "The gate is a target floor: a team's top tight end, or about five and a "
            "half targets a game. Touchdown-dependent names without weekly volume do "
            "not make the board, because a scoring drought at this position is how "
            "playoff lineups die quietly: three points from a starter is a hole no "
            "other slot covers.",
            "Read the board in two parts. The top tier is a real weekly advantage and "
            "worth paying for like one. Everything below it is a streaming decision "
            "wearing a rank: hold the best available name, and if two sit close, the "
            "one with red zone targets owns the tiebreak, because touchdowns are the "
            "only way a mid-tier tight end separates in a given week.",
        ],
        "faq": [
            ("Why is the gap between the top tight ends and the rest so big?",
             "Targets. A handful of tight ends are their team's first or second read; "
             "the rest split leftovers. That role gap is bigger than at any other "
             "position, so the per-game rates separate into a tier of weekly starters "
             "and a pool of matchup plays, and the ranks show the cliff honestly."),
            ("Should I roster two tight ends for the playoffs?",
             "Only if both are in the top tier, which almost no roster has. Otherwise "
             "the second tight end is a bench spot that scores like the waiver wire. "
             "Hold one, stream the bye or a bad matchup week, and spend the spot on a "
             "running back handcuff instead."),
            ("Is a touchdown-or-bust tight end ever the right start?",
             "In a week where you are a heavy underdog and need ceiling, yes, as a "
             "deliberate gamble. As a default, no: the board ranks the target floor "
             "higher because most weeks the bust outcome is what actually happens."),
            ("What should I look for in a streaming tight end?",
             "Targets first, red zone work second, matchup third. A tight end seeing "
             "five targets with a look near the goal line projects better than a "
             "name-brand tight end running routes as the fourth option, whatever the "
             "season totals say."),
        ],
    },
    "DEF": {
        "intro": [
            "Defense is a streaming position, and this board is built for the claim, "
            "not the season. The order is each defense's projected points per game over "
            "{span}, and the weekly projections already price the opponent in, so the "
            "defense facing the weakest offense left rises on the number itself. "
            "Expected games is information only and never moves the order. The Proj. "
            "PPG column prints that per-game number, so the gaps between defenses "
            "are visible, not just the order.",
            "Every team's defense is ranked, so the board doubles as the claim list "
            "for the remaining weeks: work from the top down, and check the Exp. Games "
            "column for a bye that lands inside your window before you spend a claim. "
            "A top-five defense whose bye sits in your semifinal is a two-move "
            "problem, not a set-and-forget answer. Sacks and turnovers drive the "
            "scoring here, not yardage allowed, so a defense that pressures a bad "
            "offensive line outranks a steadier defense facing a careful offense, "
            "even when the second defense is the better real-world unit.",
            "For the playoff weeks, the strongest play is usually a pair: two defenses "
            "whose best matchups cover different weeks beat one good defense with a "
            "hole in the final. Read this board week by week when you build that pair, "
            "because the per-game order over the whole window can hide a single bad "
            "week exactly where you cannot afford it.",
        ],
        "faq": [
            ("Should I hold one defense or carry two into the playoffs?",
             "Two, if their matchups pair well. One defense rarely has the best "
             "matchup in all three playoff weeks, and the second roster spot costs "
             "less than a semifinal played against a top offense. Build the pair from "
             "this board by checking each week, not just the overall order."),
            ("Does a defense's own offense matter?",
             "Indirectly, yes. A defense playing with a lead faces pass-heavy, "
             "desperate offenses, which is where sacks and interceptions come from. "
             "The projections price the opponent's offense; the game script that "
             "offense creates is the part worth a second look in close calls."),
            ("When should I claim my playoff defense?",
             "A week earlier than feels necessary. The defenses with the best "
             "championship-week matchups are claimed by every manager reading the "
             "same schedule, and the claim costs the same this week as next. Early is "
             "the whole edge."),
            ("My defense has a great rank but a bye in the window. What now?",
             "Keep it and pair it. The rank prices the weeks it plays, and the bye is "
             "one week to cover with the best streaming option from the middle of "
             "this board, not a reason to drop a top defense into someone else's "
             "lineup."),
        ],
    },
    "K": {
        "intro": [
            "Kicker is the other streaming slot, and this board is the claim order, "
            "not a talent ranking. The order is each kicker's projected points per "
            "game over {span}: the weekly projections already price his offense, his "
            "opponent and his stadium into that number. Expected games is information "
            "only and never moves the order. The Proj. PPG column prints that "
            "per-game number, so you can see how close the middle of the board "
            "really is.",
            "Only kickers holding a real job appear here: a kicker needs played games "
            "this season and a live projection for the weeks left, so a backup or a "
            "kicker who lost his job does not take a slot from one you can actually "
            "start. When a name you expected is missing, the job changed before the "
            "board did.",
            "The right way to use this list late is to settle. Pick the highest-ranked "
            "kicker whose offense keeps giving him attempts and whose bye is outside "
            "your window, then stop spending claims on the position. The weekly "
            "difference between mid-tier kickers is the smallest on the board, and "
            "the claims you save are worth more at running back and defense. One "
            "more check before you settle: his team's remaining schedule. A kicker "
            "whose offense finishes against defenses that bend in the red zone "
            "keeps getting the short attempts that make this position predictable.",
        ],
        "faq": [
            ("How much does the kicker himself matter versus his offense?",
             "Mostly the offense. Attempts come from drives that stall in range, so a "
             "good offense with red zone trouble is the ideal kicker setup. The "
             "kicker's own accuracy separates the very top of the board; everywhere "
             "else, opportunity is the ranking."),
            ("Should I carry a second kicker for a bye?",
             "No. Stream the bye week from the middle of this board and keep the "
             "bench spot for a handcuff or a playoff defense. A backup kicker is the "
             "one roster spot that almost never wins a week."),
            ("Do weather and domes change the order?",
             "They are inside the weekly projections already: a kicker in a dome on a "
             "high-total game projects higher than the same kicker outdoors in wind. "
             "That is priced week to week, so trust the order and check it again "
             "when the forecast turns late in the week."),
            ("When is a kicker worth a real waiver claim?",
             "Almost never on his own. The exception is the playoff settle: one claim "
             "for the top available kicker with no bye in your window, made a week "
             "early, so the position is closed while other managers spend on it "
             "later."),
        ],
    },
}


# No-bye replacements for the DEF/K how-to blocks above. Parts of the
# base DEF/K copy are written for a window that contains a bye week
# (check Exp. Games for a bye, pair a defense through its bye, settle
# on a kicker whose bye is outside the window). In a window with no
# bye left (Weeks 16-17, say) that advice is impossible to follow, so
# _ros_how_to_use_html swaps these paragraphs in by index when the
# board's window has no bye in it. Keys are (intro index, faq index)
# positions in the base entry.
_ROS_HOW_TO_NO_BYE = {
    "DEF": {
        "intro": {
            1: (
                "Every team's defense is ranked, so the board doubles as the claim list "
                "for the remaining weeks: work from the top down. No team has a bye in "
                "this window, so every defense plays every week left and there is no "
                "coverage move to plan around: the matchup is the only question. "
                "Sacks and turnovers drive the "
                "scoring here, not yardage allowed, so a defense that pressures a bad "
                "offensive line outranks a steadier defense facing a careful offense, "
                "even when the second defense is the better real-world unit."
            ),
        },
        "faq": {
            3: (
                "My top defense has a bad matchup in the final. What now?",
                "Stream that one week from the middle of this board and keep your "
                "defense for the other week. No team sits out this window, so the "
                "rental pool is the full board, and one bad matchup is not a reason "
                "to drop a top defense into someone else's lineup.",
            ),
        },
    },
    "K": {
        "intro": {
            2: (
                "The right way to use this list late is to settle. Pick the highest-ranked "
                "kicker whose offense keeps giving him attempts, then stop spending claims "
                "on the position. No team has a bye in this window, so the kicker you "
                "settle on plays every week left. The weekly "
                "difference between mid-tier kickers is the smallest on the board, and "
                "the claims you save are worth more at running back and defense. One "
                "more check before you settle: his team's remaining schedule. A kicker "
                "whose offense finishes against defenses that bend in the red zone "
                "keeps getting the short attempts that make this position predictable."
            ),
        },
        "faq": {
            1: (
                "Should I carry a second kicker?",
                "No. There is no bye left in this window, so a second kicker would "
                "only start over your settled kicker on a matchup hunch, and kicker "
                "matchups are the weakest signal on the board. Keep the bench spot "
                "for a handcuff or a playoff defense.",
            ),
            3: (
                "When is a kicker worth a real waiver claim?",
                "Almost never on his own. The exception is the playoff settle: one claim "
                "for the top available kicker, made a week "
                "early, so the position is closed while other managers spend on it "
                "later.",
            ),
        },
    },
}


def _fmt_ros_games(games) -> str:
    """Expected games as displayed: whole numbers bare, otherwise one
    decimal (the stamped ros_games are the expected games the totals are
    built on, so the cell must show that number, not a rounded-down int)."""
    try:
        g = float(games or 0)
    except (TypeError, ValueError):
        return "0"
    return str(int(g)) if g == int(g) else f"{g:.1f}"


def _fmt_ros_ppg(ppg) -> str:
    """Projected PPG as displayed on the DEF/K boards: one decimal,
    a dash when the payload carries no projection for the row."""
    try:
        return f"{float(ppg):.1f}"
    except (TypeError, ValueError):
        return "-"


def build_ros_rankings_body(ros_payload: dict, value_table: list[dict],
                            position: str | None = None,
                            role_labels: dict | None = None,
                            league_type: str = "1qb",
                            league_size: int = 12,
                            cta_signin_href: str | None = None) -> str:
    """Public rest-of-season rankings page body (overall or one position).

    ``ros_payload`` is utils.ros_rankings.load_ros_map's output; player
    names / teams come from the model value table, the same rows the
    dynasty hub reads. Overall order: projected PPG over the remaining
    window (Kaedon's settled ROS doctrine; the claims audit of
    2026-12-28 retired the VOR slot allocation and the 1QB QB
    calibration that used to reorder this list), slot-filled so each
    position's players appear in factor-model order
    (utils.ros_rankings.order_overall). Projected PPG is
    format-independent, so the ``league_type`` / ``league_size``
    arguments no longer move the overall order. Position order: the
    ROS factor model within the position. The page is a plain ranked
    list: no ROS value and no ROS PPG is displayed (Kaedon,
    2026-11-22). Exception (Kaedon, 2026-12-28): the DEF and K boards
    print a Proj. PPG column, because projected PPG is the only number
    that separates their rows; the overall and skill boards still show
    no per-game number.
    """
    league_type = "sf" if str(league_type or "").lower() == "sf" else "1qb"
    try:
        league_size = int(league_size)
    except (TypeError, ValueError):
        league_size = 12
    if league_size not in (8, 10, 12, 14):
        league_size = 12
    from dashboard_services.pages.player_page import slugify

    pos_filter = (position or "").upper() if position else None
    ros_players = (ros_payload or {}).get("players") or {}
    window = (ros_payload or {}).get("window") or {}
    start_week = window.get("start_week")
    end_week = window.get("end_week") or 17
    updated = (ros_payload or {}).get("updated") or datetime.now().strftime("%B %d, %Y")
    # The title year is the payload's SEASON, never the wall clock:
    # the 2026 season runs into January 2027, and a payload built for
    # it titled itself "2027" at midnight on Jan 1. Fall back to the
    # year in the payload's own updated stamp, then the clock.
    year = (ros_payload or {}).get("season")
    if not year:
        _yrs = re.findall(r"(?:19|20)\d{2}", str(updated))
        year = int(_yrs[-1]) if _yrs else datetime.now().year

    by_id = {str(p.get("id")): p for p in (value_table or [])
             if isinstance(p, dict) and p.get("id") is not None}
    rows = []
    for pid, fields in ros_players.items():
        meta = by_id.get(str(pid)) or {}
        pos = str(meta.get("position") or "").upper()
        if pos_filter and pos != pos_filter:
            continue
        if not pos_filter and pos in ("DEF", "K"):
            # Defenses and kickers rank on their own pages only: the
            # Overall board is the skill positions' PPG order, and a
            # streaming slot does not belong in it.
            continue
        rows.append({
            "id": str(pid),
            "name": meta.get("name") or "Unknown",
            "team": meta.get("team") or "",
            "position": pos,
            **fields,
        })

    if not pos_filter:
        from utils.ros_rankings import order_overall

        # No guest-only floor (2026-11-20 audit D3): this branch used to
        # drop ros_games < 2.0 and VOR < 0 on the overall board only,
        # which silently cut 60 of the 140 pool players (including
        # Mahomes) while the /players ROS All view, reading the same
        # map, listed everyone. One computation, every surface reads
        # the same pool: the overall list is the full eligible pool.
        # The order itself is the shared slot-fill
        # (utils.ros_rankings.order_overall): projected PPG decides
        # which slots each position occupies, and each position's
        # players fill their slots in factor order, so within-position
        # order here always matches the position pages. A final
        # monotonicity pass refills each position's slots in
        # ros_pos_rank order, so a tie the fill and the rank
        # assignment break differently can never put a lower-ranked
        # player above his position mate.
        rows = order_overall(rows, league_type=league_type)
    else:
        # Position order is the factor model (ros_score, stamped by
        # utils/ros_rankings.py) when the payload carries it; a payload
        # without scores falls back to the old ROS-total order.
        if any(r.get("ros_score") is not None for r in rows):
            rows.sort(key=lambda r: (-float(r.get("ros_score") or 0),
                                     -float(r.get("ros_ppg") or 0), r["name"]))
        else:
            rows.sort(key=lambda r: (-float(r.get("ros_total") or 0),
                                     -float(r.get("ros_ppg") or 0), r["name"]))

    window_txt = (f"Weeks {start_week} to {end_week}" if start_week
                  else "the rest of the season")
    window_span = _ros_window_span(start_week, end_week)
    if pos_filter:
        title = f"ROS {pos_filter} Rankings {year}"
        subtitle = f"{window_txt} · Full PPR · Updated {updated}"
    else:
        title = f"ROS Fantasy Football Rankings {year}"
        subtitle = f"{window_txt} · Full PPR · Updated {updated}"

    pos_nav_items = [
        ("All", "/rankings/rest-of-season"),
        ("QB", "/rankings/rest-of-season-qb"),
        ("RB", "/rankings/rest-of-season-rb"),
        ("WR", "/rankings/rest-of-season-wr"),
        ("TE", "/rankings/rest-of-season-te"),
        ("DEF", "/rankings/rest-of-season-def"),
        ("K", "/rankings/rest-of-season-k"),
    ]
    active_path = (f"/rankings/rest-of-season-{pos_filter.lower()}"
                   if pos_filter else "/rankings/rest-of-season")
    nav_html = "".join(
        f'<a class="rnk-nav-btn{" rnk-nav-btn-active" if path == active_path else ""}" href="{path}">{label}</a>'
        for label, path in pos_nav_items
    )

    # League settings (Kaedon, 2026-11-22): QB format and team size
    # for the overall order, as plain links on the same nav pattern.
    # The default shape (1QB, 12-team) keeps the bare canonical URL;
    # any other shape rides query params the route validates.
    def _settings_href(fmt: str, size: int) -> str:
        params = []
        if fmt != "1qb":
            params.append(f"fmt={fmt}")
        if size != 12:
            params.append(f"size={size}")
        return active_path + (("?" + "&".join(params)) if params else "")

    fmt_html = "".join(
        f'<a class="rnk-nav-btn{" rnk-nav-btn-active" if league_type == fmt else ""}" href="{_settings_href(fmt, league_size)}">{label}</a>'
        for label, fmt in (("1QB", "1qb"), ("Superflex", "sf"))
    )
    size_html = "".join(
        f'<a class="rnk-nav-btn{" rnk-nav-btn-active" if league_size == size else ""}" href="{_settings_href(league_type, size)}">{size}</a>'
        for size in (8, 10, 12, 14)
    )
    # The settings shape the OVERALL order only (positional lists are
    # within-position and do not move with format or size), so the
    # control renders on the overall page alone: no settings theatre
    # on a page it cannot change.
    settings_html = (
        '<div class="rnk-pos-nav rnk-settings-nav" aria-label="League settings">'
        '<span class="rnk-settings-label">Format</span>' + fmt_html
        + '<span class="rnk-settings-label">Teams</span>' + size_html
        + '</div>'
    ) if not pos_filter else ""

    # Role job labels: quiet text next to the team when the caller
    # supplies the bulk labels map; players without role data simply
    # get no span. (The dynasty hub above intentionally has none.)
    _role_text = None
    if role_labels:
        from dashboard_services.player_roles import role_label_text as _role_text

    # The Sched column is the skill positions' remaining-schedule rank
    # (matchup ratings vs that position). No such rating exists for
    # DEF/K, and their projections already price the opponent in, so
    # their pages drop the column instead of printing a column of
    # dashes.
    show_sched = pos_filter not in ("DEF", "K")

    # DEF/K print their projected PPG (Kaedon, 2026-12-28): it is the
    # number the order is built on and the only thing that separates
    # their rows, which otherwise read as a bare list of names with a
    # games count. Skill boards and the overall board keep the settled
    # no-number shape.
    show_ppg = pos_filter in ("DEF", "K")

    # Does the window contain a bye week? Read it off the board
    # itself: a team whose expected games fall short of the window's
    # week count sits a week out inside the window. DEF/K expected
    # games are scheduled games, so their rows answer this cleanly.
    # Anything unreadable keeps the bye copy (the safe default for a
    # mid-season window, where byes are live).
    window_has_bye = True
    if show_ppg and rows:
        try:
            _window_weeks = int(end_week) - int(start_week) + 1
        except (TypeError, ValueError):
            _window_weeks = None
        _games = [r.get("ros_games") for r in rows
                  if r.get("ros_games") is not None]
        if _window_weeks and _games:
            window_has_bye = any(
                float(g) < _window_weeks - 1e-9 for g in _games)

    table_rows = ""
    cta_inserted = False
    for rank, row in enumerate(rows, 1):
        name = row.get("name") or "Unknown"
        pos = (row.get("position") or "").upper()
        team = row.get("team") or ""
        slug = slugify(name)
        # Defenses and kickers have no trade-value player page (it
        # 404s), so their names render as plain text, never a dead link.
        name_html = (
            f'<span class="rnk-player-link">{html.escape(name)}</span>'
            if pos in ("DEF", "K")
            else f'<a class="rnk-player-link" href="/player/{slug}/trade-value">{html.escape(name)}</a>'
        )
        pos_badge = (
            "" if pos_filter
            else f'<span class="rnk-pos-badge" style="background:{_pc(pos)};">{html.escape(pos)}</span>'
        )
        role_txt = (_role_text(role_labels.get(str(row.get("id") or "")))
                    if _role_text else "")
        role_span = (f'<span class="rnk-role">{html.escape(role_txt)}</span>'
                     if role_txt else '')
        sched = row.get("ros_sched_rank")
        sched_html = (
            f'<span class="rnk-sched-pill">#{html.escape(str(sched))}</span>'
            if sched else '<span class="rnk-sched-none">-</span>'
        )
        table_rows += (
            f'<tr>'
            f'<td class="rnk-rank">{rank}</td>'
            f'<td class="rnk-name-cell" data-sort-value="{html.escape(name, quote=True)}">'
            f'{pos_badge}'
            f'{name_html}'
            f'<span class="rnk-team">{html.escape(team)}</span>'
            f'{role_span}'
            f'</td>'
            + (f'<td class="rnk-val rnk-col-ppg">{_fmt_ros_ppg(row.get("ros_ppg"))}</td>'
               if show_ppg else '')
            + f'<td class="rnk-val rnk-col-games">{_fmt_ros_games(row.get("ros_games"))}</td>'
            + (f'<td class="rnk-age rnk-col-sched">{sched_html}</td>'
               if show_sched else '')
            + f'</tr>'
        )
        if rank == 5 and cta_signin_href and len(rows) > 5:
            table_rows += _rankings_league_cta_rows(4, cta_signin_href)
            cta_inserted = True
    if not table_rows:
        table_rows = (f'<tr><td colspan="{3 + (1 if show_ppg else 0) + (1 if show_sched else 0)}" style="text-align:center;padding:24px;">'
                      'Rest-of-season rankings are not available right now. '
                      'They publish once the remaining schedule and projections '
                      'are set for the week.</td></tr>')
    # Explicit board state (guest trust, 2026-12-14): a positional page
    # whose pool came back empty must say so in a visible status block
    # above the table, never leave a guest with just the explainer and
    # an empty grid. Populated pages render no block.
    empty_state_html = ""
    if not rows:
        _pos_label = f"{pos_filter} " if pos_filter else ""
        empty_state_html = (
            '<div class="rnk-empty-state" role="status" '
            'style="max-width:860px;margin:18px auto 0;text-align:center;'
            'padding:18px;border:1px solid var(--border);border-radius:8px;">'
            f'<p style="margin:0 0 8px;font-weight:700;">ROS {_pos_label}'
            "rankings are not available right now.</p>"
            '<p style="margin:0;color:var(--text-muted);font-size:14px;">'
            "They publish once the remaining schedule and projections are "
            "set for the week. "
            '<a href="/rankings/rest-of-season">See the overall ROS '
            "rankings</a>.</p></div>"
        )

    import json as _json
    _items = []
    for _rank, _row in enumerate(rows[:50], 1):
        _items.append(
            '{{"@type":"ListItem","position":{},"item":{{"@type":"Person","name":"{}","jobTitle":"{}"}}}}'.format(
                _rank,
                _json.dumps(str(_row.get("name") or "Unknown"))[1:-1].replace('"', '\\"'),
                str(_row.get("position") or "").upper(),
            )
        )
    json_ld = (
        '{"@context":"https://schema.org","@type":"ItemList",'
        '"name":"' + html.escape(title, quote=True).replace('"', '\\"') + '",'
        '"itemListElement":[' + ",".join(_items) + "]}"
    )

    return f"""
<div class="rnk-page">
  <div class="rnk-hero">
    <h1 class="rnk-title">{html.escape(title)}</h1>
    <p class="rnk-subtitle">{html.escape(subtitle)}</p>
  </div>

  <div class="rnk-pos-nav">{nav_html}</div>

  {settings_html}

  {empty_state_html}

  {_ros_analysis_html(pos_filter, window_span, window_has_bye=window_has_bye)}

  <div class="rnk-table-wrap">
    <table class="rnk-table rnk-table-ros" data-sortable>
      <thead>
        <tr>
          <th class="rnk-rank">#</th>
          <th class="rnk-player">Player</th>
          {'<th class="rnk-val rnk-col-ppg">Proj. PPG</th>' if show_ppg else ''}
          <th class="rnk-val rnk-col-games">Exp. Games</th>
          {'<th class="rnk-age rnk-col-sched">Sched</th>' if show_sched else ''}
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>
  {_ros_how_to_use_html(window_span, pos_filter, window_has_bye=window_has_bye)}
  <div class="static-section" style="max-width:860px;margin:24px auto 0;text-align:center;">
    <p style="font-size:14px;color:var(--text-muted);">These are the same rankings as the Rest of Season mode on the live board, with Stretch and Playoff windows:</p>
    <a href="/players" style="display:inline-block;padding:12px 28px;border-radius:8px;background:var(--accent);color:#fff;font-size:15px;font-weight:700;text-decoration:none;">Open the live Player Rankings</a>
  </div>
  <script type="application/ld+json">
  {json_ld}
  </script>
  {_RANKINGS_CTA_SCRIPT if cta_inserted else ""}
</div>
"""
