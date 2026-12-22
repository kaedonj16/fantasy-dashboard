"""Offseason Impact Tracker page.

Server-rendered from the stored calls in
dashboard_services/impact_tracker/data/calls.json. The route only
serves this body in NFL offseason mode (gated in app.py), or on the
admin preview path; the page itself never recomputes a call. With no
stored calls it renders the empty state: what will appear here, and
when, with no sample data.

Layout mirrors the approved Impact Tracker mock: a standalone page
header (title left, calls-updated right), a filter bar (type pills,
position select, search), a counts line, collapsible transaction
cards whose collapsed head carries the affected counts and the main
player's verdict pill, then a Stock board and a Team impact section
derived from the same stored calls. Nothing on the page is invented:
sections the stored feed cannot support (grades, maps, glance
metrics) are not rendered.
"""
from __future__ import annotations

import html
from collections import Counter, OrderedDict

from ..impact_tracker import feed as _feed

_PILL_CLASS = {
    "Stock Up": "it-up",
    "Stock Down": "it-down",
    "Balanced": "it-bal",
    "No Call": "it-none",
}

_PILL_ARROW = {
    "Stock Up": "↗",
    "Stock Down": "↘",
    "Balanced": "→",
    "No Call": "—",
}

_ROLE_LABEL = {
    "primary": "The move",
    "departure": "Room left behind",
    "arrival": "New room",
    "qb_change": "QB change",
}

_TYPE_LABEL = {
    "Signing": "Free agent signing",
    "Trade": "Trade",
    "Draft pick": "Draft landing spot",
    "Extension": "Extension",
    "Status": "Status update",
    "Coaching": "Coaching change",
}

_FILTER_TYPES = [
    ("all", "All moves"),
    ("Signing", "Signings"),
    ("Trade", "Trades"),
    ("Coaching", "Coaching"),
    ("Draft pick", "Draft"),
    ("Status", "Status"),
]


def _money(v):
    if v is None:
        return None
    return "$" + f"{float(v):.2f}".rstrip("0").rstrip(".") + "M"


def _contract_html(sub):
    ctx = sub.get("contract")
    if not ctx:
        return ""
    terms = []
    if ctx.get("years"):
        terms.append(f"{ctx['years']} yr")
    total = _money(ctx.get("total_m"))
    if total:
        terms.append(f"{total} total")
    apy = _money(ctx.get("apy_m"))
    if apy:
        terms.append(f"{apy} per year")
    gua = _money(ctx.get("guaranteed_m"))
    if gua:
        terms.append(f"{gua} guaranteed")
    lines = []
    if terms:
        lines.append(
            '<div class="it-contract-terms">Contract: ' + " · ".join(terms) + "</div>")
    if ctx.get("label"):
        lines.append(f'<div class="it-contract-label">{html.escape(ctx["label"])}</div>')
    ranks = []
    if ctx.get("apy_rank"):
        ranks.append(f"#{ctx['apy_rank']} by yearly pay")
    if ctx.get("guarantee_rank"):
        ranks.append(f"#{ctx['guarantee_rank']} by guaranteed money")
    if ranks:
        lines.append(
            '<div class="it-contract-ranks">Pay rank among the reported veteran '
            f"deals in our table: {' · '.join(ranks)}.</div>")
    if ctx.get("source"):
        lines.append(
            f'<div class="it-contract-src">{html.escape(ctx["source"])}</div>')
    if not lines:
        return ""
    return '<div class="it-contract">' + "".join(lines) + "</div>"


def _pill_html(label, extra=""):
    label = label or "No Call"
    cls = _PILL_CLASS.get(label, "it-none")
    arrow = _PILL_ARROW.get(label, "—")
    return (f'<span class="it-pill {cls} {extra}">'
            f'<span class="it-pill-arrow" aria-hidden="true">{arrow}</span>'
            f'{html.escape(label)}</span>')


def _subject_html(sub, idx):
    label = sub.get("label") or "No Call"
    pos = sub.get("pos")
    badge = (f'<span class="pos-badge {html.escape(pos)}">{html.escape(pos)}</span>'
             if pos else "")
    team = sub.get("team") or ""
    role = _ROLE_LABEL.get(sub.get("role"), "")
    evidence = "".join(
        f"<li>{html.escape(line)}</li>" for line in (sub.get("evidence") or []))
    why_id = f"itwhy{idx}"
    return f"""
    <div class="it-subject">
      <div class="it-subject-main">
        {badge}
        <div class="it-subject-id">
          <span class="it-name">{html.escape(sub.get('name') or '')}</span>
          <span class="it-meta">{html.escape(team)}{(' · ' + role) if role else ''}</span>
        </div>
        {_pill_html(label)}
      </div>
      <p class="it-reason">{html.escape(sub.get('reason') or '')}</p>
      <button type="button" class="it-why-btn" aria-expanded="false"
              onclick="itToggleWhy('{why_id}', this)">Why? <span aria-hidden="true">▾</span></button>
      <div class="it-why" id="{why_id}" hidden>
        <div class="it-why-label">Evidence</div>
        <ul class="it-evidence">{evidence}</ul>
        {_contract_html(sub)}
        <div class="it-trigger"><span class="it-why-label">What changes this</span>
        {html.escape(sub.get('trigger') or '')}</div>
      </div>
    </div>"""


def _counts_html(subjects):
    counts = Counter(s.get("label") or "No Call" for s in subjects)
    parts = [f"{len(subjects)} affected"]
    for label, cls in (("Stock Up", "it-dot-up"), ("Stock Down", "it-dot-down"),
                       ("Balanced", "it-dot-bal"), ("No Call", "it-dot-none")):
        n = counts.get(label, 0)
        if n:
            parts.append(f'<span class="it-dot {cls}" aria-hidden="true"></span>{n} '
                         f'{label.replace("Stock ", "").lower()}')
    return " · ".join(parts)


def _meta_line(ev):
    """Card-head meta line, the mock's from-to line: the first sentence
    of the stored detail (origin to destination, pick, terms)."""
    detail = (ev.get("detail") or "").strip()
    if not detail:
        return ""
    sentences = detail.split(". ")
    first = sentences[0].rstrip(".")
    # Draft details carry the pick line as the second sentence; the
    # mock's meta line includes it ("... -> Team · Pick 1.03 · grade").
    if len(sentences) > 1 and sentences[1].startswith("Pick "):
        first = first + " · " + sentences[1].rstrip(".")
    # Drop the leading move-type prefix ("In-season trade, X to Y" keeps
    # the part from the origin on; "Draft, first round, pick 1.01, ..."
    # is already a meta line).
    if ", " in first and first.split(", ")[0].lower() in (
            "in-season trade", "trade", "signing", "free agent signing"):
        first = ", ".join(first.split(", ")[1:])
    return first


def _meta_html(ev):
    """Meta line as the mock renders it: origin, sky arrow, bold
    destination, then the remaining terms (pick, grade, contract)."""
    meta = _meta_line(ev)
    if " to " not in meta:
        return html.escape(meta)
    left, rest = meta.split(" to ", 1)
    dest, sep, tail = rest.partition(",")
    out = (f'{html.escape(left)} <span class="it-meta-arrow" aria-hidden="true">→</span> '
           f'<strong class="it-meta-dest">{html.escape(dest)}</strong>')
    if sep:
        out += html.escape(sep + tail)
    return out


def _read_text(ev):
    """The Read: the stored detail minus its first sentence, which the
    card head already shows as the meta line."""
    detail = (ev.get("detail") or "").strip()
    parts = detail.split(". ")
    drop = 2 if len(parts) > 1 and parts[1].startswith("Pick ") else 1
    return ". ".join(parts[drop:]) if len(parts) > drop else detail


def _event_html(ev, idx, first):
    subjects = ev.get("subjects") or []
    rows = "".join(
        _subject_html(sub, f"{idx}-{i}") for i, sub in enumerate(subjects))
    primary = next((s for s in subjects if s.get("role") == "primary"),
                   subjects[0] if subjects else None)
    head_pill = _pill_html(primary.get("label"), "it-pill-head") if primary else ""
    body_hidden = "" if first else " hidden"
    expanded = "true" if first else "false"
    open_cls = " open" if first else ""
    date_label = (ev.get("date_label") or "").upper()
    type_label = _TYPE_LABEL.get(ev.get("type") or "", ev.get("type") or "")
    search = html.escape(
        ((ev.get("headline") or "") + " " +
         " ".join(f"{s.get('name') or ''} {s.get('team') or ''}" for s in subjects)
         ).lower(), quote=True)
    positions = html.escape(
        " ".join(sorted({s.get("pos") or "" for s in subjects})), quote=True)
    return f"""
  <section class="it-card{open_cls}" data-type="{html.escape(ev.get('type') or '', quote=True)}"
           data-positions="{positions}" data-search="{search}">
    <div class="it-card-head">
      <div class="it-head-main">
        <div class="it-kicker">{html.escape(date_label)} · {html.escape(type_label.upper())}</div>
        <div class="it-headline">{html.escape(ev.get('headline') or '')}</div>
        <div class="it-meta-line">{_meta_html(ev)}</div>
      </div>
      <div class="it-head-side">
        <div class="it-head-top">
          <span class="it-counts">{_counts_html(subjects)}</span>
          <button type="button" class="it-chevron" aria-expanded="{expanded}"
                  aria-label="Expand or collapse this move"
                  onclick="itToggleCard('itcard{idx}', this)">▾</button>
        </div>
        {head_pill}
      </div>
    </div>
    <div class="it-card-body" id="itcard{idx}"{body_hidden}>
      <div class="it-read-label">The Read</div>
      <p class="it-detail">{html.escape(_read_text(ev))}</p>
      {rows}
    </div>
  </section>"""


def _board_html(events):
    rows = []
    for ev in events:
        for sub in ev.get("subjects") or []:
            if sub.get("label") in ("Stock Up", "Stock Down"):
                rows.append((sub, ev.get("headline") or ""))
    if not rows:
        return ""
    items = "".join(f"""
      <div class="it-board-row">
        <span class="pos-badge {html.escape(s.get('pos') or '')}">{html.escape(s.get('pos') or '')}</span>
        <span class="it-board-id"><span class="it-name">{html.escape(s.get('name') or '')}</span>
        <span class="it-meta">{html.escape(s.get('team') or '')} · {html.escape(headline)}</span>
        <span class="it-board-read">{html.escape(s.get('reason') or '')}</span></span>
        {_pill_html(s.get('label'))}
      </div>""" for s, headline in rows[:14])
    return f"""
  <section class="it-section">
    <h2 class="it-section-title">Stock board</h2>
    <p class="it-section-sub">The latest Stock Up and Stock Down calls in the feed, most recent first.</p>
    <div class="it-board-col">{items}</div>
  </section>"""


def _glance_html(events):
    """At a Glance: real aggregates of the stored feed (counts and
    shares of calls). No player metrics: the feed does not carry them."""
    subjects = [s for ev in events for s in (ev.get("subjects") or [])]
    counts = Counter(s.get("label") or "No Call" for s in subjects)
    total = len(subjects) or 1
    teams = {s.get("team") for s in subjects if s.get("team")}
    rows = []
    for label in ("Stock Up", "Stock Down", "Balanced", "No Call"):
        n = counts.get(label, 0)
        pct = round(100 * n / total)
        rows.append(f"""
      <div class="it-glance-row"><span class="it-glance-label">{label}</span>
      <span class="it-glance-bar"><span class="it-glance-fill {_PILL_CLASS[label]}"
        style="width:{pct}%"></span></span>
      <span class="it-glance-num">{n} · {pct}%</span></div>""")
    latest = events[0].get("date_label") if events else ""
    return f"""
  <section class="it-section it-glance">
    <h2 class="it-section-title">At a Glance</h2>
    <p class="it-section-sub">The whole feed at a glance, counted from the stored calls.</p>
    <div class="it-glance-stats">
      <div class="it-glance-stat"><span class="it-glance-big">{len(events)}</span>
        <span class="it-meta">Transactions tracked</span></div>
      <div class="it-glance-stat"><span class="it-glance-big">{len(subjects)}</span>
        <span class="it-meta">Player stock calls</span></div>
      <div class="it-glance-stat"><span class="it-glance-big">{len(teams)}</span>
        <span class="it-meta">NFL teams touched</span></div>
      <div class="it-glance-stat"><span class="it-glance-big">{html.escape(latest or '')}</span>
        <span class="it-meta">Most recent move</span></div>
    </div>
    {''.join(rows)}
  </section>"""


def _teams_html(events):
    by_team = OrderedDict()
    for ev in events:
        for sub in ev.get("subjects") or []:
            team = sub.get("team") or ""
            if not team:
                continue
            by_team.setdefault(team, Counter())[sub.get("label") or "No Call"] += 1
    if not by_team:
        return ""
    cards = []
    for team, counts in sorted(by_team.items(),
                               key=lambda kv: (-(kv[1]["Stock Up"] - kv[1]["Stock Down"]),
                                                 kv[0])):
        net = counts["Stock Up"] - counts["Stock Down"]
        lean = "Leans up" if net > 0 else "Leans down" if net < 0 else "Balanced"
        lean_cls = "it-up" if net > 0 else "it-down" if net < 0 else "it-bal"
        bits = [f"{counts[l]} {l.replace('Stock ', '').lower()}"
                for l in ("Stock Up", "Stock Down", "Balanced", "No Call") if counts[l]]
        cards.append(f"""
      <div class="it-team-card">
        <div class="it-team-top"><span class="it-team-name">{html.escape(team)}</span>
        <span class="it-pill {lean_cls} it-pill-team">{lean}</span></div>
        <div class="it-meta">{' · '.join(bits)}</div>
      </div>""")
    return f"""
  <section class="it-section">
    <h2 class="it-section-title">Team impact</h2>
    <p class="it-section-sub">Calls touching each NFL team across the whole feed. Counts only, no grades.</p>
    <div class="it-teams">{''.join(cards)}</div>
  </section>"""


_HOW_ROWS = [
    ("Direction, not size", "Calls say up, down or balanced, never how much. "
     "There is no number attached to a move."),
    ("Balanced is the starting point", "Every player starts at Balanced. "
     "A call has to be earned by the steps below."),
    ("A chain, not a vote", "The steps run in order because role and "
     "opportunity are correlated signals; adding them up would double-count."),
    ("Primary: role changes", "Job gained, lost, blocked or opened. Only "
     "this step can start a call."),
    ("Translation: role becomes opportunity", "The role change is turned "
     "once into snaps, targets and carries in the new room."),
    ("Modifiers: situation scales it", "Quarterback, line, team, money and "
     "path scale the call. They cannot create one alone, except a big "
     "contract event, and an extreme environment can start a Down."),
    ("Coaching: only what travels", "A coaching call uses the new coach's "
     "own tendencies - pace, pass rate, positional target shares - delta'd "
     "against the outgoing staff."),
    ("Fit: path and passing map", "A rookie blocked by an entrenched alpha "
     "has a path problem; an aging or expiring alpha makes him the heir."),
    ("Running backs: gap fit and situation", "Where a back runs and where "
     "the line blocks have to match, and team scoring and scripts decide "
     "how much rushing volume exists at all."),
    ("Contract: money is commitment and insulation", "A big deal at his "
     "position entrenches a player; a franchise tag is not a commitment "
     "and insulates nobody past the season."),
    ("Veto check: profile and age", "Profile and age can cap a call or "
     "pull it back to Balanced. They never create one."),
    ("Draft capital supports, never carries", "Capital backs a role "
     "projection; it does not rescue a bad landing spot on its own."),
    ("Ripples face a higher bar", "Players around the move need stronger "
     "evidence than the mover himself; most ripples stay Balanced."),
    ("One row per transaction", "Every subject of a move gets exactly one "
     "row with exactly one call, with its evidence and its trigger."),
    ("Unresolved news stays a lean", "Retirements, holdouts and pending "
     "decisions post as leans that flip when the news settles."),
]

_CHAIN_STEPS = [
    ("Start · Balanced", "Every player starts here. A call has to be earned."),
    ("Step 1 · Role", "Job gained, lost, blocked, or opened. Only this can start a call."),
    ("Step 2 · Translation", "Role turned once into snaps, targets, and carries."),
    ("Steps 3-4 · Modifiers", "Situation, contract and fit scale the call."),
    ("Step 5 · Stock call", "Profile and age can cap or pull it back. Then the direction is set."),
]


def _how_html(generated, data_through):
    steps = "".join(
        f'<div class="it-chain-step{" final" if i == len(_CHAIN_STEPS) - 1 else ""}">'
        f'<div class="it-chain-title">{html.escape(title)}</div>'
        f'<div class="it-chain-text">{html.escape(text)}</div></div>'
        + ('<div class="it-chain-arrow" aria-hidden="true">→</div>'
           if i < len(_CHAIN_STEPS) - 1 else "")
        for i, (title, text) in enumerate(_CHAIN_STEPS))
    rows = "".join(
        f'<div class="it-how-row"><div class="it-how-label">{html.escape(label)}</div>'
        f'<p class="it-how-text">{html.escape(text)}</p></div>'
        for label, text in _HOW_ROWS)
    return f"""
<section class="it-section">
  <div class="it-section-head">
    <h2 class="it-section-title">How stock calls are made</h2>
    <span class="it-section-note">Direction only, built as a chain, not a vote. Balanced is where every call starts.</span>
  </div>
  <div class="it-chain">{steps}</div>
  <div class="it-how-rows">{rows}</div>
  <p class="it-asof">Calls computed {html.escape(generated)} from data through the
  {html.escape(str(data_through))} season, stored with their evidence and not recomputed.</p>
</section>"""


def _header_html(season, updated_label, preview):
    updated = (f'<div class="it-updated">Calls updated '
               f'<strong>{html.escape(updated_label)}</strong></div>') if updated_label else ""
    banner = ('<div class="it-preview-banner">Admin preview: this page is not live. '
              'The cards at the top are the mock\'s sample data, shown only on this '
              'preview. The stored calls below them are the real feed.</div>'
              ) if preview else ""
    return f"""
<div class="it-page-head">
  <div>
    <h1 class="it-title">Offseason Impact Tracker</h1>
    <p class="it-subtitle">Every offseason move, with a stock call on every player it touches</p>
  </div>
  <div class="it-head-right">
    <div class="it-format" role="group" aria-label="League format">
      <span class="it-format-seg active">Dynasty</span>
      <button type="button" class="it-format-seg" aria-pressed="false"
              onclick="this.classList.toggle('active')">Superflex</button>
      <button type="button" class="it-format-seg" aria-pressed="false"
              onclick="this.classList.toggle('active')">PPR</button>
    </div>
    {updated}
  </div>
</div>
{banner}"""


def _empty_html(season, preview=False):
    return f"""
<div class="it-wrap">
{_header_html(season, "", preview)}
<div class="card central">
  <div class="card-body">
    <div class="it-empty">
      <h2 class="it-empty-title">No tracked moves yet</h2>
      <p>When the first signings, trades and draft picks of the {season} offseason are
      reported, each one is graded here: the player who moved, the room he left behind,
      the room he joined, and any quarterback change, each with a Stock Up, Stock Down
      or Balanced call and the evidence behind it.</p>
      <p>Calls are directional only. The tracker never puts a number on how much a move
      is worth, and a move the data cannot honestly grade is posted as a No Call with the
      reason, never a guess.</p>
    </div>
  </div>
</div>
</div>"""


def build_impact_tracker_body(season=None, preview=False) -> str:
    feed = _feed.load_feed()
    if preview:
        # Admin preview only: dummy events ride on top of the stored feed
        # in memory. The stored feed is never mutated or written back.
        from ..impact_tracker.preview_data import preview_feed
        feed = preview_feed(feed)
    if not feed or not feed.get("events"):
        return _empty_html(season or "", preview)
    season = season or feed.get("asof_season") or ""
    generated = (feed.get("generated_at") or "")[:10]
    data_through = feed.get("data_through_season") or ""
    events = feed["events"]
    total_calls = sum(len(ev.get("subjects") or []) for ev in events)
    cards = "".join(_event_html(ev, i, i == 0) for i, ev in enumerate(events))
    filter_pills = "".join(
        f'<button type="button" class="it-filter{" active" if key == "all" else ""}" '
        f'data-filter="{key}" onclick="itSetFilter(this)">{label}</button>'
        for key, label in _FILTER_TYPES)
    return f"""
<div class="it-wrap">
{_header_html(season, generated, preview)}
<div class="it-filterbar">
  <div class="it-filters">{filter_pills}</div>
  <select class="it-pos-select" aria-label="Filter by position" onchange="itApplyFilters()">
    <option value="">All positions</option>
    <option>QB</option><option>RB</option><option>WR</option><option>TE</option>
  </select>
  <input type="search" class="it-search" placeholder="Search a player or team"
         aria-label="Search a player or team" oninput="itApplyFilters()">
  <label class="it-mine"><input type="checkbox" disabled
         title="Filters to your players in this league at release"> My leagues only</label>
</div>
<p class="it-counts-line" id="itCountsLine">Showing {len(events)} of {len(events)} transactions
· {total_calls} player stock calls, most recent first.</p>
<div id="itFeed">
{cards}
</div>
<p class="it-counts-line" id="itNoResults" hidden>No moves match that filter.</p>
{_how_html(generated, data_through)}
<div class="it-glance-board">
{_glance_html(events)}
{_board_html(events)}
</div>
{_teams_html(events)}
<script>
function itToggleCard(id, btn) {{
  var el = document.getElementById(id);
  if (!el) return;
  var card = el.closest('.it-card');
  var open = el.hasAttribute('hidden');
  if (open) {{ el.removeAttribute('hidden'); }} else {{ el.setAttribute('hidden', ''); }}
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (card) card.classList.toggle('open', open);
}}
function itToggleWhy(id, btn) {{
  var el = document.getElementById(id);
  if (!el) return;
  var open = el.hasAttribute('hidden');
  if (open) {{ el.removeAttribute('hidden'); }} else {{ el.setAttribute('hidden', ''); }}
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}}
var itFilterType = 'all';
function itSetFilter(btn) {{
  itFilterType = btn.getAttribute('data-filter');
  document.querySelectorAll('.it-filter').forEach(function(b) {{
    b.classList.toggle('active', b === btn);
  }});
  itApplyFilters();
}}
function itApplyFilters() {{
  var pos = document.querySelector('.it-pos-select').value;
  var q = document.querySelector('.it-search').value.trim().toLowerCase();
  var shown = 0, calls = 0;
  document.querySelectorAll('#itFeed .it-card').forEach(function(card) {{
    var ok = (itFilterType === 'all' || card.getAttribute('data-type') === itFilterType)
      && (!pos || (card.getAttribute('data-positions') || '').split(' ').indexOf(pos) >= 0)
      && (!q || (card.getAttribute('data-search') || '').indexOf(q) >= 0);
    card.style.display = ok ? '' : 'none';
    if (ok) {{ shown++; calls += card.querySelectorAll('.it-subject').length; }}
  }});
  var line = document.getElementById('itCountsLine');
  if (line) line.textContent = 'Showing ' + shown + ' of ' +
    document.querySelectorAll('#itFeed .it-card').length +
    ' transactions · ' + calls + ' player stock calls, most recent first.';
  var none = document.getElementById('itNoResults');
  if (none) none.hidden = shown !== 0;
}}
</script>
</div>"""
