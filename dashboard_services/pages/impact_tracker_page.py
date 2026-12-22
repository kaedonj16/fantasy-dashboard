"""Offseason Impact Tracker page.

Server-rendered from the stored calls in
dashboard_services/impact_tracker/data/calls.json. The route only
serves this body in NFL offseason mode (gated in app.py); the page
itself never recomputes a call. With no stored calls it renders the
empty state: what will appear here, and when, with no sample data.
"""
from __future__ import annotations

import html

from ..impact_tracker import feed as _feed

_PILL_CLASS = {
    "Stock Up": "it-up",
    "Stock Down": "it-down",
    "Balanced": "it-bal",
    "No Call": "it-none",
}

_ROLE_LABEL = {
    "primary": "The move",
    "departure": "Room left behind",
    "arrival": "New room",
    "qb_change": "QB change",
}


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


def _subject_html(sub, idx):
    label = sub.get("label") or "No Call"
    pill = _PILL_CLASS.get(label, "it-none")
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
        <span class="it-pill {pill}">{html.escape(label)}</span>
      </div>
      <p class="it-reason">{html.escape(sub.get('reason') or '')}</p>
      <button type="button" class="it-why-btn" aria-expanded="false"
              onclick="itToggleWhy('{why_id}', this)">Why this call</button>
      <div class="it-why" id="{why_id}" hidden>
        <div class="it-why-label">Evidence</div>
        <ul class="it-evidence">{evidence}</ul>
        {_contract_html(sub)}
        <div class="it-trigger"><span class="it-why-label">What changes this</span>
        {html.escape(sub.get('trigger') or '')}</div>
      </div>
    </div>"""


def _event_html(ev, idx, first):
    subjects = "".join(
        _subject_html(sub, f"{idx}-{i}") for i, sub in enumerate(ev.get("subjects") or []))
    body_hidden = "" if first else " hidden"
    expanded = "true" if first else "false"
    return f"""
  <section class="it-card">
    <button type="button" class="it-card-head" aria-expanded="{expanded}"
            onclick="itToggleCard('itcard{idx}', this)">
      <span class="it-chip">{html.escape(ev.get('type') or '')}</span>
      <span class="it-headline">{html.escape(ev.get('headline') or '')}</span>
      <span class="it-date">{html.escape(ev.get('date_label') or '')}</span>
    </button>
    <div class="it-card-body" id="itcard{idx}"{body_hidden}>
      <p class="it-detail">{html.escape(ev.get('detail') or '')}</p>
      {subjects}
    </div>
  </section>"""


def _empty_html(season):
    return f"""
<div class="card central">
  <div class="card-header">
    <div>
      <h1 class="page-head-title">Offseason Impact Tracker</h1>
      <p class="page-head-sub">Directional stock calls on the {season} offseason, graded as moves happen.</p>
    </div>
  </div>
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
</div>"""


def build_impact_tracker_body(season=None, preview=False) -> str:
    feed = _feed.load_feed()
    if preview:
        # Admin preview only: dummy events ride on top of the stored feed
        # in memory. The stored feed is never mutated or written back.
        from ..impact_tracker.preview_data import preview_feed
        feed = preview_feed(feed)
    if not feed or not feed.get("events"):
        return _empty_html(season or "")
    season = season or feed.get("asof_season") or ""
    generated = (feed.get("generated_at") or "")[:10]
    data_through = feed.get("data_through_season") or ""
    cards = "".join(
        _event_html(ev, i, i == 0) for i, ev in enumerate(feed["events"]))
    return f"""
<div class="card central">
  <div class="card-header">
    <div>
      <h1 class="page-head-title">Offseason Impact Tracker</h1>
      <p class="page-head-sub">Stock calls on every tracked signing, trade and draft pick of the {season} offseason.</p>
    </div>
  </div>
  <div class="card-body" style="padding-top:0;">
    {('<div class="it-preview-banner">Admin preview: this page is not live. '
      'The PREVIEW DUMMY cards at the top are invented test data, shown only '
      'on this preview. The stored calls below them are the real feed.</div>')
     if preview else ''}
    <p class="it-method">Each move is graded on role first, then on how that role
    translates into opportunity. A bad enough destination environment can start a Stock
    Down call on its own; a quarterback change ripples to his pass catchers and his lead
    receiving back. Calls are directional only, never a number. Contract details from our
    own table of reported signings appear in each call's evidence as context; they never
    change a call.</p>
    <p class="it-asof">Calls computed {html.escape(generated)} from data through the
    {html.escape(str(data_through))} season, stored with their evidence and not recomputed.</p>
    {cards}
  </div>
</div>
<script>
function itToggleCard(id, btn) {{
  var el = document.getElementById(id);
  if (!el) return;
  var open = el.hasAttribute('hidden');
  if (open) {{ el.removeAttribute('hidden'); }} else {{ el.setAttribute('hidden', ''); }}
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}}
function itToggleWhy(id, btn) {{
  var el = document.getElementById(id);
  if (!el) return;
  var open = el.hasAttribute('hidden');
  if (open) {{ el.removeAttribute('hidden'); }} else {{ el.setAttribute('hidden', ''); }}
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}}
</script>"""
