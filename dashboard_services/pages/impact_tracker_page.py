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
derived from the same stored calls. Card panels (At a Glance, run /
target maps, contract panels, structured Why breakdowns) render only
when the event itself carries that data: the stored feed does not
carry it yet, the admin preview's mock events do, so the preview
renders the mock one-for-one while live cards stay evidence-only.
"""
from __future__ import annotations

import html
from collections import Counter, OrderedDict

from ..impact_tracker import feed as _feed

_PILL_CLASS = {
    "Stock Up": "it-up",
    "Major Stock Up": "it-up",
    "Stock Down": "it-down",
    "Major Stock Down": "it-down",
    "Balanced": "it-bal",
    "No Call": "it-none",
}

_PILL_ARROW = {
    "Stock Up": "↗",
    "Major Stock Up": "↗",
    "Stock Down": "↘",
    "Major Stock Down": "↘",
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
            f'<span class="arr" aria-hidden="true">{arrow}</span>'
            f'{html.escape(label)}</span>')


def _why_groups_html(why):
    """The mock's structured Why panel: a header line, the one-line
    call, Working for / Working against / Offsetting leg groups, and
    a closing chain paragraph. Renders only the parts the subject
    carries."""
    if not why:
        return ""
    parts = []
    if why.get("head"):
        parts.append(
            f'<div class="it-why-head">{html.escape(why["head"])}</div>')
    if why.get("lead"):
        parts.append(
            f'<p class="it-why-lead">{html.escape(why["lead"])}</p>')
    groups = [(key, title, cls, arrow) for key, title, cls, arrow in (
        ("for", "Working for him", "g-up", "↗"),
        ("against", "Working against him", "g-down", "↘"),
        ("offsetting", "Offsetting", "g-flat", "→")) if why.get(key)]
    cols = []
    for key, title, cls, arrow in groups:
        rows = "".join(
            f'<div class="it-leg"><span class="it-leg-arrow {cls}" '
            f'aria-hidden="true">{arrow}</span>'
            f'<span class="it-leg-k">{html.escape(leg_label)}</span>'
            f'<span class="it-leg-note">{html.escape(leg_text)}</span></div>'
            for leg_label, leg_text in why[key])
        wide = " wide" if len(groups) == 3 and key == "offsetting" else ""
        cols.append(
            f'<div class="it-why-group{wide}">'
            f'<div class="it-why-group-title {cls}">{title}</div>{rows}</div>')
    if cols:
        parts.append(f'<div class="it-why-groups">{"".join(cols)}</div>')
    if why.get("closing"):
        parts.append(
            f'<p class="it-why-closing">{html.escape(why["closing"])}</p>')
    return "".join(parts)


def _subject_html(sub, idx):
    label = sub.get("label") or "No Call"
    pos = sub.get("pos")
    badge = (f'<span class="pos-badge {html.escape(pos)}">{html.escape(pos)}</span>'
             if pos else "")
    why_id = f"itwhy{idx}"
    meta = sub.get("profile") or ""
    profile = (f'<span class="it-profile">{html.escape(meta)}</span>'
               if meta else "")
    groups = _why_groups_html(sub.get("why"))
    evidence = "".join(
        f"<li>{html.escape(line)}</li>" for line in (sub.get("evidence") or []))
    fallback = ""
    if not groups:
        fallback = (
            f'<p class="it-why-lead">{html.escape(sub.get("reason") or "")}</p>'
            f'<details class="it-why-evidence"><summary>Evidence and what changes this</summary>'
            f'<ul>{evidence}</ul>'
            f'<p>{html.escape(sub.get("trigger") or "")}</p></details>')
    return f"""
    <div class="it-player-row">
      {badge}
      <div class="it-player-id">
        <span class="it-name">{html.escape(sub.get('name') or '')}</span>
        {profile}
      </div>
      <button type="button" class="it-why-btn" aria-expanded="false"
              onclick="itToggleWhy('{why_id}', this)">Why? <span class="it-why-chev" aria-hidden="true">▾</span></button>
      {_pill_html(label)}
    </div>
    <div class="it-why-panel" id="{why_id}" hidden>
      {groups}
      {fallback}
      {_contract_html(sub)}
    </div>"""


def _counts_html(subjects):
    counts = Counter()
    for s in subjects:
        label = s.get("label") or "No Call"
        # Major variants count in their direction's bucket, as the
        # mock's card heads do ("3 down" includes a Major Stock Down).
        counts[label.replace("Major ", "")] += 1
    parts = [f"{len(subjects)} affected"]
    for label, cls, word in (("Stock Up", "dot-up", "up"),
                             ("Stock Down", "dot-down", "down"),
                             ("Balanced", "dot-flat", "balanced"),
                             ("No Call", "dot-flat", "no call")):
        n = counts.get(label, 0)
        if n:
            parts.append(f'<span class="dot {cls}" aria-hidden="true"></span>{n} {word}')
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
    out = (f'{html.escape(left)} <span class="it-arrow" aria-hidden="true">→</span> '
           f'<strong class="it-dest">{html.escape(dest)}</strong>')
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


_TONE_CLASS = {"good": "good", "bad": "bad", "neutral": ""}


def _card_glance_html(ev):
    """Per-card At a Glance panel (mock layout): label/value rows in
    two columns. Renders only when the event carries glance cells."""
    cells = ev.get("glance") or []
    if not cells:
        return ""
    rows = "".join(
        f'<div class="it-glance-cell"><span class="it-glance-label">{html.escape(label)}</span>'
        f'<span class="it-glance-value {_TONE_CLASS.get(tone, "")}">{html.escape(value)}</span></div>'
        for label, value, tone in cells)
    return f"""
      <div class="it-card-glance">
        <div class="it-panel-title">At a Glance</div>
        <div class="it-glance-grid">{rows}</div>
      </div>"""


def _tile_lv(t):
    if t.get("hot"):
        return " lv3"
    if t.get("bad"):
        return " bad"
    try:
        v = float((t.get("big") or "").rstrip("%"))
    except ValueError:
        return ""
    if "%" in (t.get("big") or ""):
        return " lv1" if v >= 25 else ""
    return " lv2" if v >= 61 else " lv1" if v >= 59 else ""


def _map_tiles_html(group, view=None, hidden=False):
    tiles_list = group.get("tiles") or []
    tiles = "".join(
        f'<div class="it-tile{_tile_lv(t)}">'
        f'<div class="it-tile-top">{html.escape(t.get("top") or "")}</div>'
        f'<div class="it-tile-big">{html.escape(t.get("big") or "")}</div>'
        f'<div class="it-tile-small">{html.escape(t.get("small") or "")}</div></div>'
        for t in tiles_list)
    wide = " wide" if len(tiles_list) > 3 else ""
    view_attr = f' data-map-view="{view}"' if view else ""
    hidden_attr = " hidden" if hidden else ""
    return f"""
        <div class="it-map-block"{view_attr}{hidden_attr}>
          <div class="it-map-block-head">{html.escape(group.get('head') or '')}</div>
          <div class="it-map-block-sub">{html.escape(group.get('sub') or '')}</div>
          <div class="it-map-tiles{wide}">{tiles}</div>
        </div>"""


def _card_map_html(ev):
    """Run map / target map panel (mock layout): two tile groups side
    by side with a caption. Renders only when the event carries a map."""
    m = ev.get("map") or {}
    if not m:
        return ""
    # The Carries/Yards toggle is live only when the event carries a
    # real second view (left_yards); without one the labels stay plain
    # spans so no dead control ships.
    left_yards = m.get("left_yards") or {}
    toggle = ""
    if m.get("toggle"):
        if left_yards:
            segs = "".join(
                f'<button type="button" class="on" data-map-set="carries" '
                f'aria-pressed="true" onclick="itSetMapView(this)">'
                f'{html.escape(seg)}</button>' if i == 0 else
                f'<button type="button" data-map-set="yards" '
                f'aria-pressed="false" onclick="itSetMapView(this)">'
                f'{html.escape(seg)}</button>'
                for i, seg in enumerate(m["toggle"]))
        else:
            segs = "".join(
                f'<span class="on" >{html.escape(seg)}</span>' if i == 0 else
                f'<span>{html.escape(seg)}</span>'
                for i, seg in enumerate(m["toggle"]))
        toggle = f'<div class="it-map-toggle">{segs}</div>'
    left_html = _map_tiles_html(m.get("left") or {},
                                view="carries" if left_yards else None)
    if left_yards:
        yards_group = dict(left_yards)
        yards_group.setdefault("head", (m.get("left") or {}).get("head"))
        left_html += _map_tiles_html(yards_group, view="yards", hidden=True)
    caption = ""
    if m.get("caption"):
        caption = (f'<p class="it-map-caption" data-map-caption="carries">'
                   f'{html.escape(m["caption"])}</p>') \
            if left_yards else \
            (f'<p class="it-map-caption">{html.escape(m["caption"])}</p>')
    if left_yards and m.get("caption_yards"):
        caption += (f'<p class="it-map-caption" data-map-caption="yards" '
                    f'hidden>{html.escape(m["caption_yards"])}</p>')
    return f"""
      <div class="it-card-map">
        <div class="it-map-head">
          <div class="it-map-title">{html.escape(m.get('title') or '')}</div>
          {toggle}
        </div>
        <div class="it-map-pair">
          {left_html}
          {_map_tiles_html(m.get('right') or {})}
        </div>
        {caption}
      </div>"""


def _card_contract_html(ev):
    """Card-level contract panel. Renders only when the event
    carries one (no current event does)."""
    panel = ev.get("contract_panel") or {}
    if not panel:
        return ""
    lines = "".join(
        f'<p class="it-why-closing">{html.escape(line)}</p>'
        for line in panel.get("lines") or [])
    return f"""
      <div class="it-card-glance">
        <div class="it-panel-title">{html.escape(panel.get('title') or 'Contract')}</div>
        {lines}
      </div>"""


def _summary_row_html(sub):
    pos = sub.get("pos")
    badge = (f'<span class="pos-badge {html.escape(pos)}">{html.escape(pos)}</span>'
             if pos else "")
    meta = sub.get("profile") or ""
    profile = (f'<span class="it-profile">{html.escape(meta)}</span>'
               if meta else "")
    return f"""
    <div class="it-player-row">
      {badge}
      <div class="it-player-id">
        <span class="it-name">{html.escape(sub.get('name') or '')}</span>
        {profile}
      </div>
      <span></span>
      {_pill_html(sub.get("label") or "No Call")}
    </div>"""


def _event_html(ev, idx, first):
    subjects = ev.get("subjects") or []
    rows = "".join(
        _subject_html(sub, f"{idx}-{i}") for i, sub in enumerate(subjects))
    summary = "".join(_summary_row_html(sub) for sub in subjects)
    primary = next((s for s in subjects if s.get("role") == "primary"),
                   subjects[0] if subjects else None)
    head_pill = _pill_html(primary.get("label"), "it-pill-head") if primary else ""
    body_hidden = "" if first else " hidden"
    summary_hidden = " hidden" if first else ""
    expanded = "true" if first else "false"
    collapsed_cls = "" if first else " is-collapsed"
    date_label = (ev.get("date_label") or "").upper()
    type_label = ev.get("type_label") or _TYPE_LABEL.get(
        ev.get("type") or "", ev.get("type") or "")
    search = html.escape(
        ((ev.get("headline") or "") + " " +
         " ".join(f"{s.get('name') or ''} {s.get('team') or ''}" for s in subjects)
         ).lower(), quote=True)
    positions = html.escape(
        " ".join(sorted({s.get("pos") or "" for s in subjects})), quote=True)
    return f"""
  <section class="it-card{collapsed_cls}" data-type="{html.escape(ev.get('type') or '', quote=True)}"
           data-positions="{positions}" data-search="{search}">
    <div class="it-card-head">
      <div class="it-card-head-main">
        <div class="it-kicker">{html.escape(date_label)} · <span class="it-kicker-type">{html.escape(type_label.upper())}</span></div>
        <div class="it-headline">{html.escape(ev.get('headline') or '')}</div>
        <span class="it-meta">{_meta_html(ev)}</span>
      </div>
      <div class="it-card-head-side">
        <div class="it-head-top">
          {head_pill}
          <button type="button" class="it-chevron" aria-expanded="{expanded}"
                  aria-label="Expand or collapse this move"
                  onclick="itToggleCard('itcard{idx}', this)">▾</button>
        </div>
        <span class="it-counts-head">{_counts_html(subjects)}</span>
      </div>
    </div>
    <div class="it-summary" id="itsum{idx}"{summary_hidden}>{summary}</div>
    <div class="it-card-body" id="itcard{idx}"{body_hidden}>
      {('<div class="it-banner"><span class="it-banner-chip">' + html.escape(ev["banner_chip"]) + '</span>' + html.escape(ev["banner"]) + '</div>') if ev.get("banner") else ""}
      <div class="it-read">
        <span class="it-read-label">The Read</span>
        {html.escape(_read_text(ev))}
      </div>
      {_card_glance_html(ev)}
      {_card_map_html(ev)}
      {_card_contract_html(ev)}
      <div class="it-players">{rows}</div>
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
        <span class="it-board-id"><span class="it-board-name">{html.escape(s.get('name') or '')}</span>
        <span class="it-board-sub">{html.escape(s.get('team') or '')} · {html.escape(headline)}</span></span>
        <span class="it-board-read">{html.escape(s.get('reason') or '')}</span>
        <span></span>
        {_pill_html(s.get('label'))}
      </div>""" for s, headline in rows[:14])
    return f"""
  <section class="it-section">
    <div class="it-section-head">
      <h2 class="it-section-title">Stock board</h2>
      <span class="it-section-note">The latest Stock Up and Stock Down calls in the feed, most recent first.</span>
    </div>
    <div class="it-board-card">{items}</div>
  </section>"""


def _glance_html(events):
    """At a Glance: real aggregates of the stored feed (counts and
    shares of calls). No player metrics: the feed does not carry them."""
    subjects = [s for ev in events for s in (ev.get("subjects") or [])]
    counts = Counter(s.get("label") or "No Call" for s in subjects)
    total = len(subjects) or 1
    teams = {s.get("team") for s in subjects if s.get("team")}
    latest = events[0].get("date_label") if events else ""
    stats = [("Transactions tracked", str(len(events))),
             ("Player stock calls", str(len(subjects))),
             ("NFL teams touched", str(len(teams))),
             ("Most recent move", latest or "")]
    stats += [(label, f"{counts.get(label, 0)} · {round(100 * counts.get(label, 0) / total)}%")
              for label in ("Stock Up", "Stock Down", "Balanced", "No Call")]
    rows = "".join(
        f'<div class="it-how-row"><div class="it-how-k">{html.escape(k)}</div>'
        f'<div class="it-how-v">{html.escape(v)}</div></div>' for k, v in stats)
    return f"""
  <section class="it-section">
    <div class="it-section-head">
      <h2 class="it-section-title">At a Glance</h2>
      <span class="it-section-note">The whole feed at a glance, counted from the stored calls.</span>
    </div>
    <div class="it-board-card">{rows}</div>
  </section>"""


def _scale5_html(value):
    """The mock's 5-tick call-strength scale: ticks at -2..+2, filled
    from the center out to the call's value, colored by direction."""
    cells = []
    for pos in (-2, -1, 0, 1, 2):
        cls = ""
        if value > 0 and 0 < pos <= value:
            cls = " on-up"
        elif value < 0 and value <= pos < 0:
            cls = " on-down"
        elif value == 0 and pos == 0:
            cls = " on-flat"
        cells.append(f'<span class="it-scale-cell{cls}"></span>')
    return f'<span class="it-scale5" aria-hidden="true">{"".join(cells)}</span>'


def _board_mock_html(board):
    """The mock's Stock board (preview only): ranked strongest first,
    with the move, the strength scale and the read for each call."""
    if not board:
        return ""
    items = "".join(f"""
      <div class="it-board-row">
        <span class="it-board-rank">{i}</span>
        <span class="pos-badge {html.escape(pos)}">{html.escape(pos)}</span>
        <span class="it-board-id"><span class="it-board-name">{html.escape(name)}</span>
        <span class="it-board-sub">{html.escape(pos)} · {html.escape(team)} · {html.escape(move)}</span>
        <span class="it-board-read">{html.escape(read)}</span></span>
        {_scale5_html(value)}
        {_pill_html(label)}
      </div>""" for i, (name, pos, team, move, label, value, read)
        in enumerate(board, start=1))
    return f"""
  <section class="it-section">
    <div class="it-section-head">
      <h2 class="it-section-title">Stock board</h2>
      <span class="it-section-note">The strongest calls of the offseason, strongest first. Direction only, no numbers attached.</span>
    </div>
    <div class="it-board-card">{items}</div>
  </section>"""


def _teams_mock_html(teams):
    """The mock's Team impact grades (preview only): each room's lean,
    its grade, and why."""
    if not teams:
        return ""

    def row(team, lean, grade, filled, text):
        lean_cls = ("rb-up" if lean == "Stock Up" else
                    "rb-down" if lean == "Stock Down" else "rb-flat")
        cells = "".join(
            f'<span class="it-roombar-cell{" on" if i < filled else ""} {lean_cls}"></span>'
            for i in range(5))
        return f"""
      <div class="it-team-row">
        <div class="it-team-main">
          <span class="it-team-name">{html.escape(team)}</span>
          <p class="it-team-text">{html.escape(text)}</p>
        </div>
        <div class="it-team-visual">
          {_pill_html(lean, "it-pill-team")}
          <div class="it-roombar">{cells}</div>
          <div class="it-roombar-labels"><span>C room</span><span>A room</span></div>
        </div>
        <span class="it-team-grade">{html.escape(grade)}</span>
      </div>"""

    cards = "".join(row(*t) for t in teams)
    return f"""
  <section class="it-section">
    <div class="it-section-head">
      <h2 class="it-section-title">Team impact grades</h2>
      <span class="it-section-note">Which rooms point up, which point down, across every tracked move so far. A team can add a player and still point down for dynasty.</span>
    </div>
    <div class="it-teams-list">{cards}</div>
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
        lean = "Stock Up" if net > 0 else "Stock Down" if net < 0 else "Balanced"
        bits = [f"{counts[l]} {l.replace('Stock ', '').lower()}"
                for l in ("Stock Up", "Stock Down", "Balanced", "No Call") if counts[l]]
        cards.append(f"""
      <div class="it-team-row">
        <div class="it-team-main">
          <span class="it-team-name">{html.escape(team)}</span>
          <p class="it-team-text">{' · '.join(bits)}</p>
        </div>
        <div class="it-team-visual">{_pill_html(lean, "it-pill-team")}</div>
      </div>""")
    return f"""
  <section class="it-section">
    <div class="it-section-head">
      <h2 class="it-section-title">Team impact</h2>
      <span class="it-section-note">Calls touching each NFL team across the whole feed. Counts only, no grades.</span>
    </div>
    <div class="it-teams-list">{''.join(cards)}</div>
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
    steps = []
    for i, (title, text) in enumerate(_CHAIN_STEPS):
        n, _, t = title.partition(" · ")
        steps.append(
            f'<div class="it-flow-step{" result" if i == len(_CHAIN_STEPS) - 1 else ""}">'
            f'<div class="n">{html.escape(n)}</div>'
            f'<div class="t">{html.escape(t or n)}</div>'
            f'<div class="d">{html.escape(text)}</div></div>')
        if i < len(_CHAIN_STEPS) - 1:
            steps.append('<div class="it-flow-arrow" aria-hidden="true">→</div>')
    rows = "".join(
        f'<div class="it-how-row"><div class="it-how-k">{html.escape(label)}</div>'
        f'<div class="it-how-v">{html.escape(text)}</div></div>'
        for label, text in _HOW_ROWS)
    return f"""
<section class="it-section">
  <div class="it-section-head">
    <h2 class="it-section-title">How stock calls are made</h2>
    <span class="it-section-note">Direction only, built as a chain, not a vote. Balanced is where every call starts.</span>
  </div>
  <div class="it-board-card">
    <div class="it-flow">{"".join(steps)}</div>
    {rows}
  </div>
  <p class="it-counts">Calls computed {html.escape(generated)} from data through the
  {html.escape(str(data_through))} season, stored with their evidence and not recomputed.</p>
</section>"""


def _header_html(season, updated_label, preview):
    updated = (f'<span>Calls updated <strong>{html.escape(updated_label)}</strong></span>'
               ) if updated_label else ""
    banner = ('<div class="it-preview-banner">Admin preview: this page is not live. '
              'It renders the approved mock\'s sample data through the real page, '
              'one-for-one, for testing only.</div>'
              ) if preview else ""
    return f"""
<div class="it-page-head">
  <div>
    <h1 class="it-title">Offseason Impact Tracker</h1>
    <p class="it-subtitle">Every offseason move, with a stock call on every player it touches</p>
  </div>
  <div class="it-updated">
    {updated}
    <div class="it-seg" role="group" aria-label="League format">
      <button type="button" class="on">Dynasty</button>
      <button type="button" onclick="itSetFormat(this)">Superflex</button>
      <button type="button" onclick="itSetFormat(this)">PPR</button>
    </div>
  </div>
</div>
{banner}"""


def _empty_html(season, preview=False):
    return f"""
<div class="it-wrap">
{_header_html(season, "", preview)}
<div class="it-empty">
      <h2 class="it-section-title">No tracked moves yet</h2>
      <p>When the first signings, trades and draft picks of the {season} offseason are
      reported, each one is graded here: the player who moved, the room he left behind,
      the room he joined, and any quarterback change, each with a Stock Up, Stock Down
      or Balanced call and the evidence behind it.</p>
      <p>Calls are directional only. The tracker never puts a number on how much a move
      is worth, and a move the data cannot honestly grade is posted as a No Call with the
      reason, never a guess.</p>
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
        f'<button type="button" class="it-chip{" on" if key == "all" else ""}" '
        f'data-filter="{key}" onclick="itSetFilter(this)">{label}</button>'
        for key, label in _FILTER_TYPES)
    return f"""
<div class="it-wrap">
{_header_html(season, generated, preview)}
<div class="it-filterbar">
  <div class="it-chipset">{filter_pills}</div>
  <select class="it-select" aria-label="Filter by position" onchange="itApplyFilters()">
    <option value="">All positions</option>
    <option>QB</option><option>RB</option><option>WR</option><option>TE</option>
  </select>
  <label class="it-search"><input type="search" placeholder="Search a player or team"
         aria-label="Search a player or team" oninput="itApplyFilters()"></label>
  <label class="it-toggle"><input type="checkbox" disabled
         title="Filters to your players in this league at release"> My leagues only</label>
</div>
<p class="it-counts" id="itCountsLine">Showing {len(events)} of {len(events)} transactions
· {total_calls} player stock calls, most recent first.</p>
<div class="it-feed" id="itFeed">
{cards}
</div>
<p class="it-counts" id="itNoResults" hidden>No moves match that filter.</p>
{_how_html(generated, data_through)}
{(_board_mock_html(feed.get("preview_board")) + _teams_mock_html(feed.get("preview_teams"))) if preview else (
'<div class="it-glance-board">' + _glance_html(events) + _board_html(events) + '</div>' + _teams_html(events))}
<script>
function itToggleCard(id, btn) {{
  var el = document.getElementById(id);
  if (!el) return;
  var card = el.closest('.it-card');
  var open = el.hasAttribute('hidden');
  if (open) {{ el.removeAttribute('hidden'); }} else {{ el.setAttribute('hidden', ''); }}
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (card) {{
    card.classList.toggle('is-collapsed', !open);
    var sum = card.querySelector('.it-summary');
    if (sum) {{ if (open) {{ sum.setAttribute('hidden', ''); }} else {{ sum.removeAttribute('hidden'); }} }}
  }}
}}
function itToggleWhy(id, btn) {{
  var el = document.getElementById(id);
  if (!el) return;
  var open = el.hasAttribute('hidden');
  if (open) {{ el.removeAttribute('hidden'); }} else {{ el.setAttribute('hidden', ''); }}
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}}
function itSetMapView(btn) {{
  var map = btn.closest('.it-card-map');
  if (!map) return;
  var view = btn.getAttribute('data-map-set');
  map.querySelectorAll('.it-map-toggle button').forEach(function(b) {{
    var on = b === btn;
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }});
  map.querySelectorAll('[data-map-view]').forEach(function(el) {{
    if (el.getAttribute('data-map-view') === view) {{
      el.removeAttribute('hidden');
    }} else {{ el.setAttribute('hidden', ''); }}
  }});
  map.querySelectorAll('[data-map-caption]').forEach(function(el) {{
    if (el.getAttribute('data-map-caption') === view) {{
      el.removeAttribute('hidden');
    }} else {{ el.setAttribute('hidden', ''); }}
  }});
}}
function itSetFormat(btn) {{
  btn.parentNode.querySelectorAll('button').forEach(function(b) {{
    b.classList.toggle('on', b === btn);
  }});
}}
var itFilterType = 'all';
function itSetFilter(btn) {{
  itFilterType = btn.getAttribute('data-filter');
  document.querySelectorAll('.it-chip').forEach(function(b) {{
    b.classList.toggle('on', b === btn);
  }});
  itApplyFilters();
}}
function itApplyFilters() {{
  var pos = document.querySelector('.it-select').value;
  var q = document.querySelector('.it-search input').value.trim().toLowerCase();
  var shown = 0, calls = 0;
  document.querySelectorAll('#itFeed .it-card').forEach(function(card) {{
    var ok = (itFilterType === 'all' || card.getAttribute('data-type') === itFilterType)
      && (!pos || (card.getAttribute('data-positions') || '').split(' ').indexOf(pos) >= 0)
      && (!q || (card.getAttribute('data-search') || '').indexOf(q) >= 0);
    card.style.display = ok ? '' : 'none';
    if (ok) {{ shown++; calls += card.querySelectorAll('.it-card-body .it-player-row').length; }}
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
