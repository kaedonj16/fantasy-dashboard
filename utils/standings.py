"""Consolidated utils module: standings.

standings, playoff bracket/picture, history, all-play

Merged from: utils/standings_divisions.py, utils/standings_viz.py, utils/playoff_bracket.py, utils/playoff_picture.py, utils/all_play.py, utils/seed_series.py, utils/season_review.py, utils/history_seasons.py.
Old import paths keep working via compatibility shims.
"""
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations


# ======================================================================
# From utils/standings_divisions.py
# ======================================================================

"""Division-aware standings helpers.

When a league has 2+ divisions with per-team assignments, standings should
group by division and seed playoff spots as division winners first, then wild
cards by record — matching Sleeper / playoff-scenario behavior.
"""

import logging

from utils.core import esc as _esc, ordinal as _ordinal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Last known-good ``roster_id -> division_id`` maps, keyed by
# ``"<platform>:<league_id>"``. Guards the Div badge (and division-aware
# standings) against transient provider responses that omit per-roster
# division assignments: with the short live-game cache TTL the league ctx
# rebuilds every couple of minutes, and one bad roster payload would
# otherwise wipe the badges until the next good rebuild.
_LAST_GOOD_DIV_MAP: Dict[str, Dict[int, int]] = {}


def _divisions_configured(settings: Optional[Mapping[str, Any]]) -> Optional[bool]:
    """True/False when league settings explicitly say divisions on/off.

    Returns None when the settings carry no division count, in which case the
    roster assignments alone decide.
    """
    try:
        raw = (settings or {}).get("divisions")
    except Exception:
        return None
    if raw in (None, ""):
        return None
    try:
        return int(raw) >= 2
    except (TypeError, ValueError):
        return None


def roster_division_map(
    rosters: Optional[Iterable[Mapping[str, Any]]],
    *,
    league_key: Optional[str] = None,
    settings: Optional[Mapping[str, Any]] = None,
) -> Dict[int, int]:
    """``roster_id -> division_id`` for teams with a positive division setting.

    When ``league_key`` is given, a non-empty result is remembered per league.
    If a later call builds an empty map for a league whose settings still show
    divisions configured, the last good map is returned instead, so a
    transient provider hiccup does not silently drop Div badges. Leagues
    without divisions are unaffected: their map stays empty because no good
    map was ever cached, and an explicit ``divisions < 2`` setting clears any
    stale entry.
    """
    out: Dict[int, int] = {}
    for r in rosters or []:
        rid = r.get("roster_id")
        if rid is None:
            continue
        try:
            div = int((r.get("settings") or {}).get("division") or 0)
        except (TypeError, ValueError):
            div = 0
        if div:
            try:
                out[int(rid)] = div
            except (TypeError, ValueError):
                continue
    if league_key:
        key = str(league_key)
        if out:
            _LAST_GOOD_DIV_MAP[key] = dict(out)
        else:
            configured = _divisions_configured(settings)
            if configured is False:
                # League explicitly runs without divisions: drop any stale map
                # rather than resurrecting one.
                _LAST_GOOD_DIV_MAP.pop(key, None)
            else:
                cached = _LAST_GOOD_DIV_MAP.get(key)
                if cached:
                    logger.warning(
                        "[divisions] roster data missing divisions for league %s, "
                        "using cached map",
                        key,
                    )
                    return dict(cached)
    return out


def div_map_for_ctx(ctx: Mapping[str, Any]) -> Dict[int, int]:
    """``roster_division_map`` with league-keyed fallback, derived from a ctx."""
    settings = ctx.get("league_settings") or (ctx.get("league") or {}).get("settings") or {}
    platform = ctx.get("platform") or "sleeper"
    league_id = ctx.get("league_id") or ctx.get("resolved_league_id")
    league_key = f"{platform}:{league_id}" if league_id else None
    return roster_division_map(ctx.get("rosters"), league_key=league_key, settings=settings)


def division_name_map(
    league: Optional[Mapping[str, Any]],
    division_ids: Iterable[int],
    rosters: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[int, str]:
    """Human labels for division ids (Sleeper ``metadata.division_N``, else fallback)."""
    meta = (league or {}).get("metadata") if isinstance(league, Mapping) else None
    if not isinstance(meta, dict):
        meta = {}
    # ESPN / some hosts store the label on each roster instead of league metadata.
    from_roster: Dict[int, str] = {}
    for r in rosters or []:
        try:
            div = int((r.get("settings") or {}).get("division") or 0)
        except (TypeError, ValueError):
            continue
        if not div or div in from_roster:
            continue
        label = (r.get("metadata") or {}).get("division_name")
        if isinstance(label, str) and label.strip():
            from_roster[div] = label.strip()

    names: Dict[int, str] = {}
    for div in sorted({int(d) for d in division_ids if d}):
        label = (
            meta.get(f"division_{div}")
            or meta.get(f"Division {div}")
            or meta.get(str(div))
            or from_roster.get(div)
        )
        if isinstance(label, str) and label.strip():
            names[div] = label.strip()
        else:
            names[div] = f"Division {div}"
    return names


def active_divisions(
    settings: Optional[Mapping[str, Any]],
    rosters: Optional[Iterable[Mapping[str, Any]]],
    *,
    league_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return division info when the league should split standings, else None.

    Active when at least two distinct per-team division ids are present. If
    ``settings.divisions`` is explicitly 0/1 we stay flat (host says no
    divisions); a missing count still splits when roster assignments exist.
    ``league_key`` enables the last-good-map fallback inside
    :func:`roster_division_map` for transient provider hiccups.
    """
    try:
        raw = (settings or {}).get("divisions")
        n_settings = int(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        n_settings = None
    by_rid = roster_division_map(rosters, league_key=league_key, settings=settings)
    unique = sorted({d for d in by_rid.values() if d})
    if len(unique) < 2:
        return None
    if n_settings is not None and n_settings < 2:
        return None
    return {
        "by_rid": by_rid,
        "ids": unique,
        "names": division_name_map(None, unique, rosters),
        "count": len(unique),
    }


def resolve_divisions(ctx: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Pull active division info from a league ctx (settings + rosters + metadata).

    Derives the league key from the ctx so the last-good-map fallback applies
    here too (division records, standings grouping).
    """
    settings = ctx.get("league_settings") or (ctx.get("league") or {}).get("settings") or {}
    rosters = ctx.get("rosters")
    platform = ctx.get("platform") or "sleeper"
    league_id = ctx.get("league_id") or ctx.get("resolved_league_id")
    league_key = f"{platform}:{league_id}" if league_id else None
    info = active_divisions(settings, rosters, league_key=league_key)
    if not info:
        return None
    league = ctx.get("league") if isinstance(ctx.get("league"), Mapping) else {}
    info["names"] = division_name_map(league, info["ids"], rosters)
    return info


def division_win_pct(div_record: Optional[Sequence[float]]) -> float:
    """Winning percentage for a ``(wins, losses, ties)`` division record.

    Ties count half a win. A team with no division games yet (or no record)
    gets 0.0, so it cannot outrank a division winner on this tiebreak alone.
    Display standings break overall-record ties by this value before PF:
    a 1-0 division team ranks above a 0-1 team with the same overall record
    even when the 0-1 team has scored more points.
    """
    if not div_record:
        return 0.0
    try:
        w, l, t = (float(x or 0) for x in div_record)
    except (TypeError, ValueError):
        return 0.0
    games = w + l + t
    if games <= 0:
        return 0.0
    return (w + 0.5 * t) / games


def playoff_seed_order(
    teams: Sequence[Mapping[str, Any]],
    *,
    division_key: str = "division",
) -> List[int]:
    """Return indices into ``teams`` in playoff-seed order (1st seed first).

    Each team mapping needs ``wins``, ``pf``, and optionally ``pa`` / ``ties``.
    With 2+ distinct divisions, division winners are seeded ahead of wild cards.

    The tiebreak chain matches the standings tables: overall wins, then
    division win% (from an optional ``div_record`` ``(w, l, t)`` per team),
    then PF, then PA. A team with no ``div_record`` counts as 0.0, so callers
    that cannot supply division records keep the old wins/PF/PA behavior.
    """
    m = len(teams)
    if m == 0:
        return []

    def _wins(t: Mapping[str, Any]) -> float:
        try:
            w = float(t.get("wins", 0) or 0)
            ti = float(t.get("ties", 0) or 0)
            return w + 0.5 * ti
        except (TypeError, ValueError):
            return 0.0

    def _pf(t: Mapping[str, Any]) -> float:
        try:
            return float(t.get("pf", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    def _pa(t: Mapping[str, Any]) -> float:
        try:
            return float(t.get("pa", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    def _div(t: Mapping[str, Any]) -> int:
        try:
            return int(t.get(division_key) or 0)
        except (TypeError, ValueError):
            return 0

    def _seed_key(t: Mapping[str, Any]) -> Tuple[float, float, float, float]:
        # Higher is better on every element (PA negated).
        return (
            _wins(t),
            division_win_pct(t.get("div_record")),
            _pf(t),
            -_pa(t),
        )

    idxs = list(range(m))
    idxs.sort(key=lambda i: _seed_key(teams[i]), reverse=True)

    divs = [_div(t) for t in teams]
    unique = {d for d in divs if d}
    if len(unique) < 2:
        return idxs

    by_div: Dict[int, List[int]] = {}
    for i, d in enumerate(divs):
        by_div.setdefault(d or 0, []).append(i)

    winners: List[int] = []
    rest: List[int] = []
    for div_idxs in by_div.values():
        # Best record in the division; stable tie-break by original index.
        w = max(div_idxs, key=lambda i: (_seed_key(teams[i]), -i))
        winners.append(w)
        rest.extend(i for i in div_idxs if i != w)

    winners.sort(key=lambda i: _seed_key(teams[i]), reverse=True)
    rest.sort(key=lambda i: _seed_key(teams[i]), reverse=True)
    return winners + rest


def assign_playoff_seeds(
    teams: Sequence[Mapping[str, Any]],
    *,
    division_key: str = "division",
) -> List[int]:
    """1-based playoff seed for each team index."""
    order = playoff_seed_order(teams, division_key=division_key)
    seeds = [0] * len(teams)
    for rank, i in enumerate(order):
        seeds[i] = rank + 1
    return seeds


def _norm_rid(rid) -> Optional[int]:
    try:
        return int(rid)
    except (TypeError, ValueError):
        return None


def division_records(df_weekly, by_rid: Mapping[int, int]) -> Dict[int, Tuple[int, int, int]]:
    """Per-team ``(wins, losses, ties)`` in games vs same-division opponents.

    Opponents are paired via ``(week, matchup_id)`` on finalized rows. A game
    counts toward the division record only when both teams carry the same
    nonzero division id. Groups that aren't exactly two teams, or rows missing
    ``matchup_id``, are skipped. Keys are int roster ids.
    """
    out: Dict[int, List[int]] = {}
    if df_weekly is None or getattr(df_weekly, "empty", True):
        return {}
    try:
        cols = set(df_weekly.columns)
    except Exception:
        return {}
    if not {"week", "matchup_id", "roster_id", "points", "points_against"} <= cols:
        return {}
    try:
        frame = df_weekly[df_weekly["finalized"] == True]  # noqa: E712
    except Exception:
        return {}
    div_of = {_norm_rid(k): v for k, v in (by_rid or {}).items()}
    for (_wk, _mid), grp in frame.groupby(["week", "matchup_id"]):
        if len(grp) != 2:
            continue
        rows = list(grp.itertuples())
        try:
            ra, rb = _norm_rid(rows[0].roster_id), _norm_rid(rows[1].roster_id)
        except AttributeError:
            continue
        if ra is None or rb is None:
            continue
        da, db = div_of.get(ra) or 0, div_of.get(rb) or 0
        if not da or da != db:
            continue
        pa = float(rows[0].points or 0)
        pb = float(rows[1].points or 0)
        for rid, won, tied in ((ra, pa > pb, pa == pb), (rb, pb > pa, pa == pb)):
            rec = out.setdefault(rid, [0, 0, 0])
            if tied:
                rec[2] += 1
            elif won:
                rec[0] += 1
            else:
                rec[1] += 1
    return {rid: (w, l, t) for rid, (w, l, t) in out.items()}


def format_record(wins: int, losses: int, ties: int = 0,
                  div_record: Optional[Tuple[int, int, int]] = None) -> str:
    """``'2-1'`` / ``'2-1-1'``, with the division record appended as
    ``'2-1 (2-0)'`` when ``div_record`` is given (ties shown only when > 0)."""
    rec = f"{int(wins)}-{int(losses)}"
    if int(ties or 0):
        rec += f"-{int(ties)}"
    if div_record is not None:
        dw, dl, dt = (int(x or 0) for x in div_record)
        div = f"{dw}-{dl}"
        if dt:
            div += f"-{dt}"
        rec += f" ({div})"
    return rec


def format_record_html(wins: int, losses: int, ties: int = 0,
                       div_record: Optional[Tuple[int, int, int]] = None) -> str:
    """HTML version of :func:`format_record` for table cells and meta lines.

    The whole record sits in ``<span class="st-record">`` (``white-space:
    nowrap``) so ``'2-0 (1-0)'`` never wraps mid-record on narrow phones, and
    the parenthesized division part gets ``<span class="st-div-rec">`` (muted,
    slightly smaller) to help it fit. Plain-text callers keep using
    ``format_record``.
    """
    import html as _html
    rec = f"{int(wins)}-{int(losses)}"
    if int(ties or 0):
        rec += f"-{int(ties)}"
    rec_html = _html.escape(rec)
    if div_record is not None:
        dw, dl, dt = (int(x or 0) for x in div_record)
        div = f"{dw}-{dl}"
        if dt:
            div += f"-{dt}"
        rec_html += f' <span class="st-div-rec">({_html.escape(div)})</span>'
    return f'<span class="st-record">{rec_html}</span>'


def division_records_for_ctx(ctx: Mapping[str, Any]) -> Optional[Dict[int, Tuple[int, int, int]]]:
    """``{roster_id: (w, l, t)}`` vs division opponents from the ctx's weekly
    frame, or ``None`` when the league doesn't use divisions. Callers pass the
    result straight into renderers so records show as ``'2-1 (2-0)'``."""
    info = resolve_divisions(ctx) or {}
    by_rid = info.get("by_rid") or {}
    if not by_rid:
        return None
    return division_records(ctx.get("df_weekly"), by_rid)


def is_division_game(rid_a: Any, rid_b: Any,
                     div_by_rid: Optional[Mapping[Any, Any]] = None) -> bool:
    """True when both roster ids are in the same nonzero division.

    Returns False when the league has no divisions (empty/None map), when
    either team is unassigned, or when the ids are missing/unparseable.
    """
    if not div_by_rid:
        return False
    try:
        da = int((div_by_rid.get(int(rid_a)) if rid_a is not None else None) or 0)
        db = int((div_by_rid.get(int(rid_b)) if rid_b is not None else None) or 0)
    except (TypeError, ValueError):
        return False
    return bool(da) and da == db


# ======================================================================
# From utils/standings_viz.py
# ======================================================================

"""Server-rendered SVG scatter charts for league-wide team views.

Two league scatters shared by the Graphs page and the team modal's Graphs tab
(both call the same functions so the two surfaces can't drift):

  - luck_quadrant_svg: all-play win rate (true strength, x) vs actual win rate
    (y), with a dashed y=x "deserved" diagonal. Above the line = lucky, below =
    unlucky. Position is the signal; an amber/blue point tint (CVD-safe) only
    reinforces it.
  - value_age_svg: average roster age (x) vs total dynasty value (y), split into
    quadrants by the league medians (young+loaded / win-now / rebuilding / aging).

Pure string builders (no app/pandas imports) so they unit-test cleanly and run
identically server-side on either surface. Colors use CSS custom properties with
literal fallbacks so they adapt to light/dark themes.
"""


# CVD-safe reinforcement colors (position is the primary encoding).
_LUCK = "#f59e0b"    # amber: luckier than scoring earned
_UNLUCK = "#3b82f6"  # blue: unluckier than scoring earned
_NEU = "#94a3b8"     # gray: within a game of deserved
_ACCENT = "#6366f1"  # indigo: neutral team marker for value/age

# Point labels get a background-colored halo (paint-order stroke) so they stay
# legible where teams cluster and labels overlap points/gridlines.
_LBL = ('font-size="9.5" fill="var(--text,#334155)" paint-order="stroke" '
        'stroke="var(--card,#ffffff)" stroke-width="2.5" stroke-linejoin="round"')


# _esc imported from utils.core (cleanup Batch 1 dedup). Canonical adds
# quote escaping (attribute-safe) and renders None as "" not "None".


def _point_label(owner, cx, cy, rad, x0, x1, y0, y1) -> str:
    """Full team-name label for a scatter point, kept inside the plot frame.

    The flip threshold is computed from the label's own estimated width
    (about 5.5px per character at the 9.5px label size) instead of a fixed
    pixel guess, the label is end-anchored when it cannot fit on the right,
    and its baseline is clamped inside the frame (pushed below points near
    the top edge and above points near the bottom edge) so names are never
    hard-truncated or clipped by the frame."""
    name = str(owner)
    est = len(name) * 5.5
    ly = cy + 3
    if cy < y0 + 34:
        # Near the top edge the label goes below the point, clear of the
        # quadrant corner labels that sit in the top band.
        ly = cy + rad + 13
    elif cy > y1 - 16:
        ly = cy - rad - 7
    ly = max(y0 + 10, min(y1 - 4, ly))
    esc = _esc(name)
    if cx + rad + 3 + est <= x1:
        return f'<text x="{cx + rad + 3:.1f}" y="{ly:.1f}" {_LBL}>{esc}</text>'
    if cx - rad - 3 - est >= x0:
        return f'<text x="{cx - rad - 3:.1f}" y="{ly:.1f}" {_LBL} text-anchor="end">{esc}</text>'
    if cx >= (x0 + x1) / 2:
        return f'<text x="{x1 - 2:.1f}" y="{ly:.1f}" {_LBL} text-anchor="end">{esc}</text>'
    return f'<text x="{x0 + 2:.1f}" y="{ly:.1f}" {_LBL}>{esc}</text>'


def luck_quadrant_svg(analysis: dict, viewer_owner: str = "", owner_colors: dict = None) -> str:
    """SVG scatter of actual win% (y) vs all-play win% (x) with a 'deserved'
    diagonal. Points use the shared per-owner color map (identity); the luck
    signal is the position above/below the diagonal. Returns '' when fewer than
    3 teams have played, or before any team has actually won a game (at season
    start every point sits on the zero line and the chart is meaningless)."""
    rows: List[Tuple[str, dict]] = [
        (o, a) for o, a in (analysis or {}).items()
        if a.get("games") and a["games"] > 0
    ]
    if len(rows) < 3:
        return ""
    if sum(float(a.get("actual_wins") or 0) for _, a in rows) <= 0:
        return ""

    colors = owner_colors or {}
    W, H, pad = 460, 340, 44
    x0, y0, x1, y1 = pad, 16, W - 16, H - pad

    def sx(pct):  # all-play % -> x
        return x0 + pct * (x1 - x0)

    def sy(pct):  # actual % -> y (inverted)
        return y1 - pct * (y1 - y0)

    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="width:100%;max-width:520px;height:auto;display:block;margin:0 auto;" '
        f'class="luck-quadrant" role="img" '
        f'aria-label="Performance vs luck: each team plotted by all-play win rate against actual win rate">'
    ]
    parts.append(
        f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" '
        f'stroke="var(--border,#e2e8f0)" stroke-width="1"/>'
    )
    for g in (0.25, 0.5, 0.75):
        parts.append(f'<line x1="{sx(g):.1f}" y1="{y0}" x2="{sx(g):.1f}" y2="{y1}" stroke="var(--border,#e2e8f0)" stroke-width="0.5" opacity="0.5"/>')
        parts.append(f'<line x1="{x0}" y1="{sy(g):.1f}" x2="{x1}" y2="{sy(g):.1f}" stroke="var(--border,#e2e8f0)" stroke-width="0.5" opacity="0.5"/>')
    # "Deserved" diagonal (y = x).
    parts.append(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="var(--text-muted,#94a3b8)" stroke-width="1.5" stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{x0+8}" y="{y0+16}" font-size="11" font-weight="700" fill="{_LUCK}">Lucky</text>')
    parts.append(f'<text x="{x1-8}" y="{y1-8}" font-size="11" font-weight="700" fill="{_UNLUCK}" text-anchor="end">Unlucky</text>')
    parts.append(f'<text x="{(x0+x1)/2:.0f}" y="{H-8}" font-size="11" fill="var(--text-muted,#94a3b8)" text-anchor="middle">All-play win rate (true strength) &rarr;</text>')
    parts.append(f'<text x="14" y="{(y0+y1)/2:.0f}" font-size="11" fill="var(--text-muted,#94a3b8)" text-anchor="middle" transform="rotate(-90 14 {(y0+y1)/2:.0f})">Actual win rate &rarr;</text>')

    for owner, a in sorted(rows, key=lambda r: r[1]["all_play_pct"]):
        ax = sx(a["all_play_pct"])
        ay = sy(a["actual_wins"] / a["games"])
        delta = a.get("luck_delta", 0)
        col = colors.get(str(owner)) or _NEU
        is_me = viewer_owner and str(owner) == str(viewer_owner)
        r = 7 if is_me else 5
        ring = ' stroke="var(--text,#0f172a)" stroke-width="2"' if is_me else ' stroke="#fff" stroke-width="1"'
        sign = "+" if delta > 0 else ""
        parts.append(
            f'<g><title>{_esc(owner)}: {a["actual_wins"]:.0f} actual wins vs '
            f'{a["expected_wins"]:.1f} expected ({sign}{delta:.1f})</title>'
            f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="{r}" fill="{col}"{ring}/>'
        )
        parts.append(_point_label(owner, ax, ay, r, x0, x1, y0, y1) + '</g>')

    parts.append("</svg>")
    return "".join(parts)


def _median(vals: List[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def value_age_svg(rows: List[dict], viewer_owner: str = "", owner_colors: dict = None) -> str:
    """SVG scatter of total dynasty value (y) vs average roster age (x), split
    into quadrants by the league medians. Younger + more valuable (top-left) is
    the ascending-dynasty corner. Points use the shared per-owner color map.
    Returns '' with fewer than 3 valued teams."""
    pts = [
        r for r in (rows or [])
        if (r.get("total_value") or 0) > 0 and (r.get("avg_age") or 0) > 0
    ]
    if len(pts) < 3:
        return ""
    colors = owner_colors or {}

    ages = [float(r["avg_age"]) for r in pts]
    vals = [float(r["total_value"]) for r in pts]
    a_min, a_max = min(ages), max(ages)
    v_min, v_max = min(vals), max(vals)
    # Pad the ranges a touch so edge points aren't glued to the frame.
    a_pad = max((a_max - a_min) * 0.12, 0.5)
    v_pad = max((v_max - v_min) * 0.12, 1.0)
    a_lo, a_hi = a_min - a_pad, a_max + a_pad
    v_lo, v_hi = v_min - v_pad, v_max + v_pad
    a_med, v_med = _median(ages), _median(vals)

    W, H, pad = 460, 340, 46
    x0, y0, x1, y1 = pad, 16, W - 16, H - pad

    def sx(age):
        return x0 + (age - a_lo) / max(a_hi - a_lo, 1e-9) * (x1 - x0)

    def sy(val):
        return y1 - (val - v_lo) / max(v_hi - v_lo, 1e-9) * (y1 - y0)

    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="width:100%;max-width:520px;height:auto;display:block;margin:0 auto;" '
        f'class="luck-quadrant" role="img" '
        f'aria-label="Dynasty value versus average roster age for each team">'
    ]
    parts.append(
        f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" '
        f'stroke="var(--border,#e2e8f0)" stroke-width="1"/>'
    )
    # Median split lines make the four quadrants.
    mx, my = sx(a_med), sy(v_med)
    parts.append(f'<line x1="{mx:.1f}" y1="{y0}" x2="{mx:.1f}" y2="{y1}" stroke="var(--text-muted,#94a3b8)" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>')
    parts.append(f'<line x1="{x0}" y1="{my:.1f}" x2="{x1}" y2="{my:.1f}" stroke="var(--text-muted,#94a3b8)" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>')
    # Corner labels (younger is left, more valuable is up).
    parts.append(f'<text x="{x0+8}" y="{y0+15}" font-size="10" font-weight="700" fill="var(--text-muted,#94a3b8)">Young &amp; loaded</text>')
    parts.append(f'<text x="{x1-8}" y="{y0+15}" font-size="10" font-weight="700" fill="var(--text-muted,#94a3b8)" text-anchor="end">Win-now</text>')
    parts.append(f'<text x="{x0+8}" y="{y1-8}" font-size="10" font-weight="700" fill="var(--text-muted,#94a3b8)">Rebuilding</text>')
    parts.append(f'<text x="{x1-8}" y="{y1-8}" font-size="10" font-weight="700" fill="var(--text-muted,#94a3b8)" text-anchor="end">Aging out</text>')
    # Axis titles.
    parts.append(f'<text x="{(x0+x1)/2:.0f}" y="{H-8}" font-size="11" fill="var(--text-muted,#94a3b8)" text-anchor="middle">Average roster age &rarr;</text>')
    parts.append(f'<text x="14" y="{(y0+y1)/2:.0f}" font-size="11" fill="var(--text-muted,#94a3b8)" text-anchor="middle" transform="rotate(-90 14 {(y0+y1)/2:.0f})">Total dynasty value &rarr;</text>')

    for r in sorted(pts, key=lambda r: r["total_value"]):
        owner = r["owner"]
        px, py = sx(float(r["avg_age"])), sy(float(r["total_value"]))
        is_me = viewer_owner and str(owner) == str(viewer_owner)
        rad = 7 if is_me else 5
        col = colors.get(str(owner)) or _ACCENT
        ring = ' stroke="var(--text,#0f172a)" stroke-width="2"' if is_me else ' stroke="#fff" stroke-width="1"'
        parts.append(
            f'<g><title>{_esc(owner)}: {r["total_value"]:.0f} total value, '
            f'{r["avg_age"]:.1f} avg age</title>'
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}"{ring}/>'
        )
        parts.append(_point_label(owner, px, py, rad, x0, x1, y0, y1) + '</g>')

    parts.append("</svg>")
    return "".join(parts)


# ======================================================================
# From utils/playoff_bracket.py
# ======================================================================

"""Derive a Sleeper-shaped winners bracket from weekly matchup rows.

Fleaflicker and MFL do not publish a bracket object. Playoff weeks still
have paired matchups. This helper turns those rows into the
``{r, m, t1, t2, t1_from, t2_from, w, l}`` shape ``playoff_bracket``
already renders.

When playoff weeks have not been played yet, ``build_full_bracket``
projects the complete bracket from standings order so the Playoff Picture
tab is not empty all season.
"""

from collections import defaultdict


def _rid(row: dict) -> Optional[int]:
    raw = row.get("roster_id")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _mid(row: dict, fallback: int) -> int:
    try:
        return int(row.get("matchup_id") or fallback)
    except (TypeError, ValueError):
        return fallback


def _pts(row: dict) -> Optional[float]:
    raw = row.get("points")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def pair_matchup_sides(rows: Iterable[dict]) -> List[tuple[int, dict, dict]]:
    """Group roster rows that share a ``matchup_id`` into two-team games."""
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for i, row in enumerate(rows or [], 1):
        if not isinstance(row, dict):
            continue
        if _rid(row) is None:
            continue
        grouped[_mid(row, i)].append(row)
    out: List[tuple[int, dict, dict]] = []
    for mid, sides in grouped.items():
        if len(sides) < 2:
            continue
        out.append((mid, sides[0], sides[1]))
    return sorted(out, key=lambda g: g[0])


def _winner_loser(left: dict, right: dict) -> tuple[Optional[int], Optional[int]]:
    p1, p2 = _pts(left), _pts(right)
    r1, r2 = _rid(left), _rid(right)
    if p1 is None or p2 is None or r1 is None or r2 is None:
        return None, None
    # Unplayed / 0-0 games stay undecided.
    if p1 == 0 and p2 == 0:
        return None, None
    if p1 > p2:
        return r1, r2
    if p2 > p1:
        return r2, r1
    return None, None


def _round_length(value: Any) -> int:
    """Weeks per playoff round: 2 only when explicitly confirmed as 2.

    Anything else (missing, 1, unparseable, other lengths) fails closed
    to the one-week rounds the derivation has always assumed, matching
    ``playoff_round_week_spans`` in dashboard_services/service.py.
    """
    try:
        return 2 if int(value) == 2 else 1
    except (TypeError, ValueError):
        return 1


def derive_bracket_from_matchups(
    matchups_by_week: Dict[Any, Sequence[dict]],
    playoff_week_start: int,
    *,
    kind: str = "winners",
    max_rounds: int = 4,
    seed_order: Optional[Sequence[Any]] = None,
    weeks_per_round: int = 1,
) -> List[Dict[str, Any]]:
    """Build bracket rounds from playoff-week matchup rows.

    ``kind`` other than ``winners`` returns [] (consolation is not derived).

    ``weeks_per_round`` is the league's round length (default 1, the
    historical behavior: one week per round). When it is 2, consecutive
    weeks are grouped into rounds: a pairing's scores aggregate across
    both weeks of its round and the round crowns ONE winner, and only
    once the round's second week carries scores for that pairing --
    leading after leg 1 decides nothing (fail-closed, no winner from
    leg 1 alone). The emitted rows keep the one-week shape (``r`` is
    the round number, ``m``/``week`` come from the round's first leg;
    match-score consumers key on ``m`` and span by ``r``, so the
    aggregate is what their span sums reproduce).
    """
    if str(kind or "winners").lower() != "winners":
        return []
    try:
        start = int(playoff_week_start)
    except (TypeError, ValueError):
        return []
    if start <= 0:
        return []
    wpr = _round_length(weeks_per_round)

    weeks = []
    for raw in (matchups_by_week or {}):
        try:
            week = int(raw)
        except (TypeError, ValueError):
            continue
        if start <= week < start + max_rounds * wpr:
            weeks.append(week)
    weeks = sorted(set(weeks))

    if wpr == 1:
        out: List[Dict[str, Any]] = []
        for i, week in enumerate(weeks):
            rows = matchups_by_week.get(week) or matchups_by_week.get(str(week)) or []
            for mid, left, right in pair_matchup_sides(rows):
                winner, loser = _winner_loser(left, right)
                out.append({
                    "r": i + 1,
                    "m": mid,
                    "t1": _rid(left),
                    "t2": _rid(right),
                    "t1_from": None,
                    "t2_from": None,
                    "w": winner,
                    "l": loser,
                    "derived": True,
                    "week": week,
                })
        return _winners_bracket_only(out, seed_order=seed_order)

    # Two-week rounds: group each round's consecutive weeks, aggregate
    # each pairing's scores over the round, decide at most once.
    grouped: Dict[tuple, Dict[str, Any]] = {}
    order: List[tuple] = []
    for week in weeks:
        round_no = (week - start) // wpr + 1
        round_start = start + (round_no - 1) * wpr
        final_week = round_start + wpr - 1
        rows = matchups_by_week.get(week) or matchups_by_week.get(str(week)) or []
        for mid, left, right in pair_matchup_sides(rows):
            t1, t2 = _rid(left), _rid(right)
            if t1 is None or t2 is None:
                continue
            key = (round_no, frozenset((t1, t2)))
            agg = grouped.get(key)
            if agg is None:
                agg = {
                    "r": round_no,
                    "m": mid,
                    "t1": t1,
                    "t2": t2,
                    "totals": {},
                    "final_pts": {},
                    "week": round_start,
                }
                grouped[key] = agg
                order.append(key)
            for row in (left, right):
                rid, pts = _rid(row), _pts(row)
                if rid is None or pts is None:
                    continue
                agg["totals"][rid] = agg["totals"].get(rid, 0.0) + pts
                if week == final_week:
                    agg["final_pts"][rid] = pts
    out = []
    for key in order:
        agg = grouped[key]
        t1, t2 = agg["t1"], agg["t2"]
        winner = loser = None
        final_pts = agg["final_pts"]
        # Decided only when the round's second week actually scored
        # this pairing (both sides present, not an unplayed 0-0):
        # a leg-1 lead is a lead, never a result.
        if t1 in final_pts and t2 in final_pts \
                and not (final_pts[t1] == 0 and final_pts[t2] == 0):
            winner, loser = _winner_loser(
                {"roster_id": t1, "points": agg["totals"].get(t1)},
                {"roster_id": t2, "points": agg["totals"].get(t2)},
            )
        out.append({
            "r": agg["r"],
            "m": agg["m"],
            "t1": t1,
            "t2": t2,
            "t1_from": None,
            "t2_from": None,
            "w": winner,
            "l": loser,
            "derived": True,
            "week": agg["week"],
        })
    return _winners_bracket_only(out, seed_order=seed_order)


def _winners_bracket_only(
    rows: List[Dict[str, Any]],
    *,
    seed_order: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Drop consolation games from a derived bracket.

    Providers like Fleaflicker schedule EVERY team during playoff
    weeks (non-qualifiers play consolation games), so the raw
    derivation above reads the whole league as the playoff field:
    the prior-season rules deriver stamped a 12-team field and a
    Week 16 start on an 8-team / Week 15 league (92916) because of
    exactly this. ``kind="winners"`` must mean the winners bracket.

    Structural test: in a completed bracket the championship game
    is a final-round game whose participants are BOTH still
    undefeated (every placement game involves a team that already
    lost). A consolation bracket can crown its own undefeated
    champion, so when several such games exist the tie breaks on
    ``seed_order`` (standings order): the real finalists are the
    best-seeded pair. Walking down from the final, a game belongs
    to the winners bracket when its winner appears as a participant
    in a later winners game; bye teams enter as participants of
    those games. Consolation winners keep winning placement games
    but never reach the final's chain, so their games fall out.

    Fail-soft by design: when no completed final can be identified
    (playoffs in progress, a single round played, an unbreakable
    tie), the rows pass through unchanged rather than risk dropping
    real winners games.
    """
    by_round: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows or []:
        by_round.setdefault(row.get("r"), []).append(row)
    if len(by_round) < 2:
        return rows
    rounds = sorted(r for r in by_round if isinstance(r, int))
    if len(rounds) < 2:
        return rows
    losses: Dict[Any, int] = {}
    final = None
    for r in rounds:
        if r == rounds[-1]:
            cands = [
                g for g in by_round[r]
                if g.get("t1") is not None and g.get("t2") is not None
                and not losses.get(g.get("t1"), 0)
                and not losses.get(g.get("t2"), 0)
            ]
            if len(cands) == 1:
                final = cands[0]
            elif len(cands) > 1 and seed_order:
                rank = {rid: i for i, rid in enumerate(seed_order)}

                def _seed_sum(g):
                    return (rank.get(g.get("t1"), len(rank) + 1)
                            + rank.get(g.get("t2"), len(rank) + 1))

                cands.sort(key=_seed_sum)
                if _seed_sum(cands[0]) < _seed_sum(cands[1]):
                    final = cands[0]
        for g in by_round[r]:
            if g.get("l") is not None:
                losses[g["l"]] = losses.get(g["l"], 0) + 1
    if final is None:
        return rows
    keep = {(final.get("r"), final.get("m"))}
    participants = {final.get("t1"), final.get("t2")}
    for r in reversed(rounds[:-1]):
        for g in by_round[r]:
            if g.get("w") is not None and g.get("w") in participants:
                keep.add((g.get("r"), g.get("m")))
                participants.add(g.get("t1"))
                participants.add(g.get("t2"))
    return [row for row in rows if (row.get("r"), row.get("m")) in keep]


def project_bracket_from_seeds(
    seed_roster_ids: Sequence[Any],
    *,
    playoff_teams: int = 6,
) -> List[Dict[str, Any]]:
    """First-round pairings from standings order when playoff weeks are empty.

    Standard field: 4 teams (1v4, 2v3), 6 teams (3v6 and 4v5; 1 and 2 bye),
    8 teams (1v8, 4v5, 2v7, 3v6). Other sizes pair the bottom of the field
    and leave the top as byes.
    """
    seeds: List[int] = []
    for raw in seed_roster_ids or []:
        try:
            seeds.append(int(raw))
        except (TypeError, ValueError):
            continue
    try:
        n = int(playoff_teams or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        n = len(seeds)
    seeds = seeds[:n]
    if len(seeds) < 2:
        return []

    # Number of first-round games = field size minus next power-of-two byes.
    import math
    bracket = 1 << int(math.ceil(math.log2(max(len(seeds), 2))))
    byes = bracket - len(seeds)
    playing = seeds[byes:]
    if len(playing) < 2:
        return []
    games = []
    lo, hi = 0, len(playing) - 1
    mid = 1
    while lo < hi:
        games.append({
            "r": 1,
            "m": mid,
            "t1": playing[lo],
            "t2": playing[hi],
            "t1_from": None,
            "t2_from": None,
            "w": None,
            "l": None,
            "derived": True,
            "projected": True,
        })
        mid += 1
        lo += 1
        hi -= 1
    return games


def _canonical_seed_order(size: int) -> List[int]:
    """Bracket slot order for a ``size``-slot single-elim bracket.

    Recursive standard seeding: order(2n) interleaves each seed s from
    order(n) with its complement 2n+1-s, so adjacent pairs sum to size+1
    (size 8 -> [1, 8, 4, 5, 2, 7, 3, 6]).
    """
    if size <= 1:
        return [1]
    prev = _canonical_seed_order(size // 2)
    out: List[int] = []
    for s in prev:
        out.append(s)
        out.append(size + 1 - s)
    return out


def build_full_bracket(
    seed_roster_ids: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Complete projected single-elim bracket for a seeded field.

    ``seed_roster_ids`` is the field in seed order (index 0 = #1 seed). The
    bracket size is the next power of two; the top (size - field) seeds get
    byes into round 2. First-round pairs follow canonical bracket seed
    order; later rounds are wired with t1_from/t2_from {"w": match_id}.
    Returns matches in the Sleeper bracket shape
    {r, m, t1, t2, t1_from, t2_from, w, l} for any field size >= 2.
    """
    seeds = list(seed_roster_ids or [])
    field = len(seeds)
    if field < 2:
        return []

    import math
    size = 1 << int(math.ceil(math.log2(field)))
    order = _canonical_seed_order(size)

    # Slot occupants in bracket order; seeds beyond the field are bye slots.
    slots: List[Any] = [
        seeds[s - 1] if s <= field else None for s in order
    ]

    matches: List[Dict[str, Any]] = []
    mid = 1
    # Each entry is ("team", rid) or ("match", match_id) advancing onward.
    entries: List[tuple] = [("team", rid) for rid in slots]
    rnd = 1
    while len(entries) > 1:
        nxt: List[tuple] = []
        for i in range(0, len(entries), 2):
            a, b = entries[i], entries[i + 1]
            if a[0] == "team" and a[1] is None:
                nxt.append(b)  # bye: the other side advances untouched
                continue
            if b[0] == "team" and b[1] is None:
                nxt.append(a)
                continue
            match = {
                "r": rnd,
                "m": mid,
                "t1": a[1] if a[0] == "team" else None,
                "t2": b[1] if b[0] == "team" else None,
                "t1_from": {"w": a[1]} if a[0] == "match" else None,
                "t2_from": {"w": b[1]} if b[0] == "match" else None,
                "w": None,
                "l": None,
                "projected": True,
            }
            matches.append(match)
            nxt.append(("match", mid))
            mid += 1
        entries = nxt
        rnd += 1
    return matches


def complete_bracket_with_games(
    seed_roster_ids: Sequence[Any],
    actual_games: Sequence[dict],
) -> Optional[List[Dict[str, Any]]]:
    """Overlay actually-served games onto the full projected bracket.

    Platforms that materialize their bracket round by round (ESPN posts
    each round only once the previous one finishes; Fleaflicker / MFL
    scoreboards carry only the weeks already scheduled) serve just the
    early rounds mid-playoffs. Rendering those games alone mislabels
    them -- a lone served round reads as "Finals" however early it is --
    and drops the byes and later rounds entirely. This merge keeps the
    served games (their real teams and recorded winners) and projects
    only the rounds the platform has not posted yet, wired with
    ``{"w": match_id}`` links off the served ones, the shape
    ``build_full_bracket`` already projects when no games exist at all.

    ``actual_games`` must be winners-bracket games only, every
    participant a member of the seeded field. Returns None when the
    served games contradict the standard bracket structure (a served
    game in a covered round whose pairing matches no bracket slot --
    e.g. a reseeding league): the caller then serves the actual games
    alone rather than a scaffold that disagrees with them.
    """
    seeds: List[int] = []
    for raw in seed_roster_ids or []:
        try:
            seeds.append(int(raw))
        except (TypeError, ValueError):
            continue
    if len(seeds) < 2:
        return None
    scaffold = build_full_bracket(seeds)
    if not scaffold:
        return None

    games: List[dict] = []
    for g in actual_games or []:
        if not isinstance(g, dict) or g.get("r") is None:
            continue
        try:
            t1 = int(g.get("t1")) if g.get("t1") is not None else None
        except (TypeError, ValueError):
            t1 = None
        try:
            t2 = int(g.get("t2")) if g.get("t2") is not None else None
        except (TypeError, ValueError):
            t2 = None
        if t1 is None or t2 is None:
            continue
        games.append({"r": g.get("r"), "m": g.get("m"), "t1": t1,
                      "t2": t2, "w": g.get("w"), "l": g.get("l")})
    if not games:
        return None
    by_round: Dict[Any, List[dict]] = defaultdict(list)
    for g in games:
        by_round[g["r"]].append(g)

    used: set = set()
    resolved_winner: Dict[Any, Any] = {}

    def _side_team(match, side):
        rid = match.get(side)
        if rid is not None:
            return rid
        fs = match.get(f"{side}_from")
        if isinstance(fs, dict) and fs.get("w") is not None:
            return resolved_winner.get(fs["w"])
        return None

    rounds = sorted({m.get("r") for m in scaffold})
    for r in rounds:
        round_games = by_round.get(r, [])
        round_matches = [m for m in scaffold if m.get("r") == r]
        if r == rounds[0] and round_games:
            # First round: prefer participant-set matching (the
            # canonical seed pairs). Division-based brackets pair
            # differently though (Fleaflicker 92916 serves 1v8, 2v7,
            # 3v4, 5v6 in seed order), so when the sets do not line
            # up, substitute the served games positionally -- a
            # bracket feed lists its first round in bracket order --
            # and later rounds still wire off the real games.
            def _overlay(match, found):
                used.add(id(found))
                match["t1"] = found["t1"]
                match["t2"] = found["t2"]
                match["w"] = found["w"]
                match["l"] = found["l"]
                match.pop("projected", None)
                match["derived"] = True
                resolved_winner[match["m"]] = found["w"]

            matched_all = True
            for match in round_matches:
                p1 = _side_team(match, "t1")
                p2 = _side_team(match, "t2")
                found = None
                if p1 is not None and p2 is not None:
                    for g in round_games:
                        if id(g) not in used \
                                and {g["t1"], g["t2"]} == {p1, p2}:
                            found = g
                            break
                if found is None:
                    matched_all = False
                    break
                _overlay(match, found)
            if matched_all:
                continue
            if len(round_games) != len(round_matches):
                return None
            used.clear()
            resolved_winner.clear()
            for match, found in zip(round_matches, round_games):
                _overlay(match, found)
            continue
        for match in round_matches:
            p1 = _side_team(match, "t1")
            p2 = _side_team(match, "t2")
            if p1 is not None and p2 is not None:
                found = None
                for g in round_games:
                    if id(g) not in used and {g["t1"], g["t2"]} == {p1, p2}:
                        found = g
                        break
                if found is not None:
                    used.add(id(found))
                    match["t1"] = found["t1"]
                    match["t2"] = found["t2"]
                    match["w"] = found["w"]
                    match["l"] = found["l"]
                    match.pop("projected", None)
                    match["derived"] = True
                    resolved_winner[match["m"]] = found["w"]
                    continue
                if round_games:
                    # The platform serves this round but pairs these
                    # teams elsewhere: its bracket is not the standard
                    # structure (reseeding). Trust its games alone.
                    return None
                # Round not posted yet: project it with the resolved
                # participants filled in.
                match["t1"] = p1
                match["t2"] = p2
                resolved_winner[match["m"]] = None
            else:
                if p1 is not None:
                    match["t1"] = p1
                if p2 is not None:
                    match["t2"] = p2
                resolved_winner[match["m"]] = None
    leftovers = [g for g in games if id(g) not in used]
    if leftovers:
        # A served game matched no bracket slot (wrong field size, a
        # pairing the standard structure cannot hold): serve the
        # platform's games alone rather than dropping real games.
        return None
    return sorted(scaffold, key=lambda m: (m.get("r"), m.get("m")))


def bracket_round_name(round_no, total_rounds) -> str:
    """Name a bracket round from the bracket's own shape: the last
    round is the Final, the one before it the Semifinal, then the
    Quarterfinal; anything earlier is numbered. No name is invented
    when the shape is unknown."""
    try:
        r = int(round_no)
        t = int(total_rounds)
    except (TypeError, ValueError):
        return ""
    if r < 1 or t < 1 or r > t:
        return ""
    if r == t:
        return "Final"
    if r == t - 1:
        return "Semifinal"
    if r == t - 2:
        return "Quarterfinal"
    return f"Round {r}"


def bracket_alive_rids(bracket, round_weeks=None, as_of_week=None) -> Optional[set]:
    """Roster ids still alive in a winners bracket, from the bracket alone.

    Participants are the direct ``t1``/``t2`` slots across every match;
    a team is out once a decided match names it the loser (``l``, or
    the direct side that is not ``w`` when only the winner is stamped).
    Returns None when the bracket carries no participants at all, so
    callers fall back to their previous behaviour instead of treating
    every team as eliminated.

    ``round_weeks`` ({round: (first_week, last_week)}, from
    service.playoff_round_week_spans) plus ``as_of_week`` gate the
    loser check the same way service.playoff_bracket gates its
    rendering: a match whose round span ends after ``as_of_week`` is
    a mid-round leg, so its recorded loser is NOT out yet -- the
    aggregate can still flip in the remaining leg. Either argument
    missing keeps the recorded w/l behaviour exactly as before, so
    one-week leagues (span end == the round's only week) are
    unchanged once their week has been played.
    """
    matches = [b for b in (bracket or []) if isinstance(b, dict)]
    participants: set = set()
    losers: set = set()
    for b in matches:
        if round_weeks and as_of_week is not None:
            try:
                _span = (round_weeks or {}).get(b.get("r"))
                if _span is None:
                    _span = (round_weeks or {}).get(int(b.get("r")))
                if _span is not None and int(as_of_week) < int(_span[1]):
                    # Mid-round leg: participants still count, but no
                    # loser is credited from this match yet.
                    for side in ("t1", "t2"):
                        _v = b.get(side)
                        if _v is not None:
                            participants.add(str(_v))
                    continue
            except (TypeError, ValueError):
                pass
        direct = {}
        for side in ("t1", "t2"):
            v = b.get(side)
            if v is not None:
                direct[side] = str(v)
                participants.add(str(v))
        w = b.get("w")
        if w is None:
            continue
        w_s = str(w)
        l = b.get("l")
        if l is not None:
            losers.add(str(l))
        elif w_s in direct.values():
            for rid in direct.values():
                if rid != w_s:
                    losers.add(rid)
    if not participants:
        return None
    return participants - losers


def bracket_final_match(bracket) -> Optional[Dict[str, Any]]:
    """The winners bracket's final match (the lone match in its last
    round), or None when the shape does not determine one."""
    matches = [b for b in (bracket or []) if isinstance(b, dict)]

    def _round(b):
        try:
            return int(b.get("r"))
        except (TypeError, ValueError):
            return None

    rounds = [r for r in (_round(b) for b in matches) if r is not None]
    if not rounds:
        return None
    last = max(rounds)
    finals = [b for b in matches if _round(b) == last]
    if len(finals) != 1:
        return None
    return finals[0]


def bracket_final_rids(bracket) -> set:
    """Roster ids CONFIRMED in the bracket final: the final match's
    direct slots, plus the already-decided winners of the matches its
    feeder specs point at. A team whose feeder match is undecided is
    not a finalist yet and is not returned."""
    final = bracket_final_match(bracket)
    if final is None:
        return set()
    out: set = set()
    by_mid = {}
    for b in (bracket or []):
        if isinstance(b, dict) and b.get("m") is not None:
            by_mid[str(b.get("m"))] = b
    for side in ("t1", "t2"):
        v = final.get(side)
        if v is not None:
            out.add(str(v))
            continue
        spec = final.get(f"{side}_from")
        if isinstance(spec, dict) and spec.get("w") is not None:
            feed = by_mid.get(str(spec.get("w")))
            if feed is not None and feed.get("w") is not None:
                out.add(str(feed.get("w")))
    return out


def bracket_next_step(bracket, roster_id) -> Optional[Dict[str, Any]]:
    """A team's next step in a winners bracket, from the bracket alone.

    ``bracket`` is a list of matches in the Sleeper bracket shape
    ({r, m, t1, t2, t1_from, t2_from, w, l}); a slot is filled either by
    a direct roster id or by a ``{"w": match_id}`` feeder spec.

    Returns None when the bracket does not contain the team or the
    next step cannot be determined from it (callers fall back to a
    plain display, never a guessed opponent). Otherwise a dict:

    - ``is_bye``: the team's first match is later than the bracket's
      first round (it enters on a bye).
    - ``current_match`` / ``current_round``: the team's latest match
      on the bracket's main path (its first match for a bye team).
    - ``feeding_match``: for a bye team, the earlier-round match whose
      winner joins the team's first match (when that match is the
      other side's source); None otherwise.
    - ``next_match`` / ``next_round``: the match the team advances to
      by winning its current match, when a later match's feeder spec
      points at it AND the current match's recorded result (once
      decided) actually sends the team that way; None otherwise.
    - ``next_opponent_rid``: the next match's other side when it is a
      direct team; ``next_winner_of``: the next match's other side
      when it is the winner of another match (that match dict); both
      None when the other side is not determined by the bracket.
    - ``total_rounds``: the bracket's round count.

    Placement games (Sleeper ``p`` set above 1, e.g. the 5th Place
    game) are not on the main path: they are terminal, so they never
    anchor a current match, never count as a round, and never supply
    a next step. A team whose main-path run has ended (it lost and
    dropped into a placement game) gets no next step at all, never
    the semifinal line from the match it lost (Kaedon, 2026-12-28:
    the dashboard's 5th Place card read "Winner faces I love Riley
    in the Semifinal").
    """
    matches = [b for b in (bracket or []) if isinstance(b, dict)]

    def _placement(b):
        try:
            return int(b.get("p"))
        except (TypeError, ValueError):
            return None

    matches = [b for b in matches
               if (_placement(b) is None or _placement(b) == 1)
               and not b.get("placement_family")]
    if not matches or roster_id is None:
        return None
    rid = str(roster_id)

    def _round(b):
        try:
            return int(b.get("r"))
        except (TypeError, ValueError):
            return None

    rounds = sorted({r for r in (_round(b) for b in matches) if r is not None})
    if not rounds:
        return None
    by_mid: Dict[str, dict] = {}
    for b in matches:
        if b.get("m") is not None:
            by_mid[str(b.get("m"))] = b

    def _direct(b, side):
        v = b.get(side)
        return None if v is None else str(v)

    def _feeder(b, side):
        spec = b.get(f"{side}_from")
        if isinstance(spec, dict):
            # Winners brackets feed on {"w": match}; losers brackets
            # also feed on {"l": match} (the loser drops down).
            for key in ("w", "l"):
                if spec.get(key) is not None:
                    return by_mid.get(str(spec.get(key)))
        return None

    mine = [
        b for b in matches
        if rid in (_direct(b, "t1"), _direct(b, "t2"))
    ]
    if not mine:
        return None
    first = min(mine, key=lambda b: (_round(b) is None, _round(b) or 0))
    first_round = _round(first)
    if first_round is None:
        return None
    is_bye = first_round > rounds[0]
    # The current match is the team's LATEST main-path match, not its
    # first: once a quarterfinal is decided, the winner is playing the
    # semifinal and the loser is playing a placement game, so a next
    # step read off the first match is last round's line.
    current = first if is_bye else max(
        mine, key=lambda b: (_round(b) or 0))
    current_round = _round(current)
    out: Dict[str, Any] = {
        "is_bye": is_bye,
        "current_match": current,
        "current_round": current_round,
        "total_rounds": len(rounds),
        "feeding_match": None,
        "next_match": None,
        "next_round": None,
        "next_opponent_rid": None,
        "next_winner_of": None,
    }
    if is_bye:
        # The other side of the team's first match: a feeder match
        # (the game to watch this week) or a direct team.
        side = "t2" if _direct(first, "t1") == rid else "t1"
        feed = _feeder(first, side)
        if feed is not None:
            out["feeding_match"] = feed
        else:
            out["next_opponent_rid"] = _direct(first, side)
        return out
    # Win-and-advance: a later match whose feeder spec names the
    # current match. A feeder is followed only when it matches the
    # current match's recorded result: a {"w": ...} feeder needs the
    # team to be the match's winner (or the match still undecided),
    # a {"l": ...} feeder its loser. A decided loss never advances
    # the team along the winner's path.
    cur_mid = str(current.get("m")) if current.get("m") is not None else None
    if cur_mid is not None:
        cur_w = _direct(current, "w")
        cur_l = _direct(current, "l")
        decided = cur_w is not None or cur_l is not None

        def _feeds_team(spec):
            if not isinstance(spec, dict):
                return False
            if str(spec.get("w")) == cur_mid:
                return not decided or cur_w == rid
            if str(spec.get("l")) == cur_mid:
                return not decided or cur_l == rid
            return False

        for b in matches:
            if (_round(b) or 0) <= current_round:
                continue
            for side in ("t1", "t2"):
                spec = b.get(f"{side}_from")
                if _feeds_team(spec):
                    out["next_match"] = b
                    out["next_round"] = _round(b)
                    other = "t2" if side == "t1" else "t1"
                    out["next_opponent_rid"] = _direct(b, other)
                    if out["next_opponent_rid"] is None:
                        out["next_winner_of"] = _feeder(b, other)
                    return out
    return out


def postseason_card_info(winners, losers, roster_id, current_round_no=None):
    """Postseason state for one team from the two brackets, for the
    /portfolio league cards.

    ``current_round_no`` is the bracket round being played this week
    (derived by the caller from the week offset into the playoffs);
    when None it defaults to each bracket's first round.

    Returns None when neither bracket contains the team. Otherwise a
    dict:

    - ``kind``: "winners" or "losers" (toilet bowl).
    - ``round`` / ``total_rounds`` / ``round_label``: the round the
      team plays in this week (or enters in, on a bye).
    - ``is_bye``: the team has no match in the current round; its
      first match is a later round.
    - ``feeding_match``: for a bye team, the current-round match that
      feeds its first match (raw bracket dict); ``feeding_advances``
      is "winner" or "loser" -- in the losers bracket the LOSER of the
      feeding game drops into the bye team's path.
    - ``placement``: "champion" / "runner_up" (winners final decided),
      "toilet_champion" (the team LOST the losers final, i.e. last
      place), or None.
    - ``eliminated``: the team's latest match is decided, names it
      the loser, and it has no later appearance -- never inferred
      from absence in the current round.
    - ``next_opponent_rid``: for a bye team whose first match's other
      side is a direct team (no feeding game), that confirmed
      opponent.

    Fail-closed: every state above is positively confirmed by the
    bracket (see _scan). A team that appears only in a future match
    or a feeder spec, or whose round name would be inferred from a
    partially materialized bracket's counted rounds, yields None
    (or the other bracket's confirmed state) -- never a manufactured
    round, bye, or final claim.
    """
    if roster_id is None:
        return None
    rid = str(roster_id)

    def _round(b):
        try:
            return int(b.get("r"))
        except (TypeError, ValueError):
            return None

    def _scan(bracket, kind):
        # Fail-closed (Kaedon, 2026-12-21): a state is returned only
        # when the bracket POSITIVELY confirms it for this team -- a
        # direct or decided-feeder-resolved slot in the current round,
        # a direct slot in a later first match (a confirmed bye), a
        # decided final naming the team, or a decided loss that ends
        # the team's run. Anything inferred -- an appearance only in a
        # future match's feeder spec, a placement game, a round total
        # counted from a partially materialized bracket -- returns
        # None (unknown) so no strip/seed/placement is manufactured.
        matches = [b for b in (bracket or []) if isinstance(b, dict)]
        # Placement games (Sleeper ``p`` set, ESPN consolation games
        # merged into the winners return) are not the bracket's final
        # path: a semifinal loser's 3rd-place game must not count as a
        # round, a current match, or a final appearance. The p == 1
        # match IS the bracket's final and stays.
        matches = [b for b in matches
                   if (b.get("p") is None or b.get("p") == 1)
                   and not b.get("placement_family")]
        if not matches:
            return None
        rounds = sorted({r for r in (_round(b) for b in matches) if r is not None})
        if not rounds:
            return None
        by_mid = {}
        for b in matches:
            if b.get("m") is not None:
                by_mid[str(b.get("m"))] = b

        def _resolve(b, side):
            v = b.get(side)
            if v is not None:
                return str(v)
            spec = b.get(f"{side}_from")
            if isinstance(spec, dict):
                for key in ("w", "l"):
                    if spec.get(key) is not None:
                        feed = by_mid.get(str(spec.get(key)))
                        if feed is not None and feed.get(key) is not None:
                            return str(feed.get(key))
            return None

        def _direct(b):
            return rid in (str(b.get("t1")) if b.get("t1") is not None else None,
                           str(b.get("t2")) if b.get("t2") is not None else None)

        mine = [b for b in matches
                if rid in (_resolve(b, "t1"), _resolve(b, "t2"))]
        if not mine:
            return None
        total = len(rounds)
        cur = current_round_no if current_round_no in rounds else rounds[0]
        # Named rounds (Final / Semifinal / Quarterfinal) are read
        # from the bracket's total, so they are only claimed when the
        # bracket's final is positively identified in the data: the
        # last round's lone match, or its p == 1 match. A partially
        # materialized bracket (ESPN posts consolation rounds as they
        # are played) has neither, and its counted total would
        # manufacture a "Final" out of round 1 -- fall back to the
        # numbered round, which is read, not inferred.
        final = bracket_final_match(matches)
        if final is None:
            for b in matches:
                if _round(b) == rounds[-1] and b.get("p") == 1:
                    final = b
                    break

        def _label(r):
            if final is not None:
                return bracket_round_name(r, total)
            return f"Round {r}" if r else ""

        info = {
            "kind": kind, "round": cur, "total_rounds": total,
            "round_label": _label(cur),
            "is_bye": False, "feeding_match": None,
            "feeding_advances": None, "placement": None,
            "eliminated": False, "next_opponent_rid": None,
        }
        # Final placement: the identified final, decided, naming the
        # team. (For the losers bracket only the lone-match final
        # counts: on Sleeper shapes the p == 1 losers match decides
        # the losers bracket's winner, not last place, so its loser
        # is never read as the toilet champion.)
        _placement_final = bracket_final_match(matches)
        if kind == "winners":
            _placement_final = _placement_final or final
        if _placement_final is not None and _round(_placement_final) == rounds[-1]:
            _fin = _placement_final
            w = str(_fin.get("w")) if _fin.get("w") is not None else None
            l = str(_fin.get("l")) if _fin.get("l") is not None else None
            if kind == "winners":
                if w == rid:
                    info["placement"] = "champion"
                elif l == rid:
                    info["placement"] = "runner_up"
            elif kind == "losers" and l == rid:
                # Losing the toilet-bowl final is last place.
                info["placement"] = "toilet_champion"
            if info["placement"]:
                info["round"] = rounds[-1]
                info["round_label"] = bracket_round_name(rounds[-1], total)
                return info
        # Scaffold-final confirmation, early (2026-12-30): when
        # EVERY match in the derived current round is already
        # decided, that round is over -- a caller whose round lags
        # (ESPN settings carry no playoff_week_start) would
        # otherwise keep the finalist on the finished round. If the
        # final's feeder spec resolves to this team through one of
        # those decided matches, the championship appearance is
        # positively confirmed. A mid-round leg (any current-round
        # match undecided) never fires this: its recorded leaders
        # are not finalists yet.
        _cur_matches = [b for b in matches if _round(b) == cur]
        if _cur_matches and all(b.get("w") is not None
                                for b in _cur_matches):
            _fin_m2 = bracket_final_match(matches)
            if _fin_m2 is not None and _round(_fin_m2) == rounds[-1] \
                    and _round(_fin_m2) != cur:
                for _side in ("t1", "t2"):
                    if _fin_m2.get(_side) is not None:
                        continue
                    _spec = _fin_m2.get(f"{_side}_from")
                    if not (isinstance(_spec, dict)
                            and _spec.get("w") is not None):
                        continue
                    _feed = by_mid.get(str(_spec.get("w")))
                    if (_feed is not None
                            and _feed.get("w") is not None
                            and str(_feed.get("w")) == rid):
                        info["round"] = rounds[-1]
                        info["round_label"] = _label(rounds[-1])
                        return info
        this_round = [b for b in mine if _round(b) == cur]
        if this_round:
            return info
        first = min(mine, key=lambda b: (_round(b) is None, _round(b) or 0))
        if (_round(first) or 0) > cur and _direct(first):
            # Confirmed bye: the team's first match is later and
            # names the team DIRECTLY. Its other side's feeder match
            # is the game to watch this round; when the other side is
            # a direct team too, that team is the confirmed opponent.
            info["is_bye"] = True
            info["round"] = _round(first)
            info["round_label"] = _label(_round(first))
            step = bracket_next_step(matches, rid)
            if step is not None:
                info["next_opponent_rid"] = step.get("next_opponent_rid")
                if step.get("feeding_match") is not None:
                    feed = step["feeding_match"]
                    info["feeding_match"] = feed
                    side = "t2" if str(first.get("t1")) == rid else "t1"
                    spec = first.get(f"{side}_from") or {}
                    info["feeding_advances"] = (
                        "loser" if isinstance(spec, dict) and spec.get("l") is not None
                        else "winner")
            return info
        # Confirmed finalist through the scaffold final (ESPN's
        # complete_bracket_with_games shape): the final's slot is a
        # feeder spec whose match is DECIDED and names this team as
        # its winner. That is positive confirmation of a championship
        # appearance even when the derived current round lags a round
        # behind (ESPN settings carry no playoff_week_start, so the
        # caller's round can be rounds[0]). A direct slot in a future
        # final, or a feeder whose match is undecided, is NOT this:
        # both stay unknown below.
        _fin_m = bracket_final_match(matches)
        if _fin_m is not None and _round(_fin_m) == rounds[-1]:
            for _side in ("t1", "t2"):
                if _fin_m.get(_side) is not None:
                    continue
                _spec = _fin_m.get(f"{_side}_from")
                if not (isinstance(_spec, dict)
                        and _spec.get("w") is not None):
                    continue
                _feed = by_mid.get(str(_spec.get("w")))
                if (_feed is not None
                        and _feed.get("w") is not None
                        and str(_feed.get("w")) == rid
                        and (_round(_feed) or 0) < rounds[-1]):
                    info["round"] = rounds[-1]
                    info["round_label"] = _label(rounds[-1])
                    return info
        # No confirmed current match and no confirmed bye. An
        # appearance in a later match (direct or via a feeder spec)
        # is a future game, not a current state: unknown, never a
        # manufactured round claim.
        if any((_round(b) or 0) > cur for b in mine):
            return None
        # Every appearance is in an earlier round. Eliminated only
        # when the team's latest match is DECIDED and names it the
        # loser -- a win whose next round is not posted yet, or an
        # undecided match, is unknown, not elimination.
        last_round = max(_round(b) for b in mine if _round(b) is not None)
        last = [b for b in mine if _round(b) == last_round]
        if any(str(b.get("l")) == rid for b in last
               if b.get("l") is not None):
            info["eliminated"] = True
            info["round"] = last_round
            info["round_label"] = _label(last_round)
            return info
        return None

    win_info = _scan(winners, "winners")
    lose_info = _scan(losers, "losers")
    # A team playing this week is in exactly one bracket's current
    # round; prefer the live (non-bye, non-eliminated) read, winners
    # first. A bye in the winners bracket outranks a stale losers read.
    for cand in (win_info, lose_info):
        if cand and not cand["is_bye"] and not cand["eliminated"]:
            return cand
    for cand in (win_info, lose_info):
        if cand and cand["placement"]:
            return cand
    for cand in (win_info, lose_info):
        if cand and cand["is_bye"]:
            return cand
    return win_info or lose_info


def hero_odds_stage(winners, losers, roster_id, current_round_no=None, *,
                    field_size=None, round_weeks=None, as_of_week=None):
    """Staged hero-odds state for one team, from the brackets alone.

    Returns None when the bracket does not positively confirm a stage
    (callers fall back to their previous odds display, never a guessed
    stage). Otherwise a dict with ``stage`` in:

    - ``semifinal_chase``: the team is alive in a winners-bracket round
      BEFORE the semifinal round -- it still has to win to reach the
      semis, so the hero's big number is its semifinal odds.
    - ``title``: the team is alive in the semifinal round or later, or
      enters on a bye (a bye team is already in the semis, so it skips
      the chase stage) -- the hero's big number is its title odds.
    - ``eliminated``: the team made the playoffs and its run is over
      (a decided loss ending its run, or runner-up in a decided
      final) -- the hero shows Title Odds 0%.
    - ``missed``: the bracket's final is positively identified, its
      field is complete (the participant count reaches the league's
      verified ``field_size``) and this team is not in it -- the hero
      hides the odds tile. Absence from a partial bracket, or a field
      whose size is unknown, is NOT a miss and returns None.

    A decided champion returns None: the championship-game tile owns
    that state, not this staging. Two-week rounds: ``round_weeks``
    (service.playoff_round_week_spans) plus ``as_of_week`` gate the
    elimination read exactly as in bracket_alive_rids -- a recorded
    loser in a round whose span has not ended is not out yet, and the
    caller's ``current_round_no`` (span-derived) only advances once a
    round actually ends, so no stage progresses mid-round.
    """
    if roster_id is None:
        return None
    rid = str(roster_id)
    matches = [b for b in (winners or []) if isinstance(b, dict)]
    matches = [b for b in matches
               if (b.get("p") is None or b.get("p") == 1)
               and not b.get("placement_family")]
    if not matches:
        return None

    def _round(b):
        try:
            return int(b.get("r"))
        except (TypeError, ValueError):
            return None

    rounds = sorted({r for r in (_round(b) for b in matches)
                     if r is not None})
    if not rounds:
        return None
    # The bracket's final must be positively identified before any
    # stage (or miss) is claimed from its shape.
    final = bracket_final_match(matches)
    if final is None:
        for b in matches:
            if _round(b) == rounds[-1] and b.get("p") == 1:
                final = b
                break
    if final is None:
        return None
    by_mid = {}
    for b in matches:
        if b.get("m") is not None:
            by_mid[str(b.get("m"))] = b

    def _resolve(b, side):
        v = b.get(side)
        if v is not None:
            return str(v)
        spec = b.get(f"{side}_from")
        if isinstance(spec, dict):
            for key in ("w", "l"):
                if spec.get(key) is not None:
                    feed = by_mid.get(str(spec.get(key)))
                    if feed is not None and feed.get(key) is not None:
                        return str(feed.get(key))
        return None

    participants = set()
    for b in matches:
        for side in ("t1", "t2"):
            r = _resolve(b, side)
            if r is not None:
                participants.add(r)

    info = postseason_card_info(winners, losers, rid, current_round_no)
    if info and info.get("kind") == "winners":
        if info.get("placement") == "champion":
            return None
        eliminated = bool(info.get("eliminated")) \
            or info.get("placement") == "runner_up"
        if eliminated and round_weeks and as_of_week is not None:
            alive = bracket_alive_rids(
                matches, round_weeks, as_of_week)
            if alive is not None and rid in alive:
                eliminated = False
        if eliminated:
            return {"stage": "eliminated",
                    "round": info.get("round"),
                    "total_rounds": info.get("total_rounds")}
        if info.get("is_bye"):
            return {"stage": "title",
                    "round": info.get("round"),
                    "total_rounds": info.get("total_rounds")}
        cur = info.get("round")
        if cur not in rounds:
            return None
        pos = rounds.index(cur)
        # The semifinal round is the second-to-last round. Before it
        # the team is chasing the semis; in it (or the final) the
        # title is the headline.
        if len(rounds) >= 2 and pos < len(rounds) - 2:
            stage = "semifinal_chase"
        else:
            stage = "title"
        return {"stage": stage, "round": cur,
                "total_rounds": info.get("total_rounds")}
    if rid in participants:
        # In the field but its current state is not positively
        # confirmed (e.g. it won and the next round is not posted).
        return None
    try:
        fs = int(field_size)
    except (TypeError, ValueError):
        fs = None
    if fs and len(participants) >= fs:
        return {"stage": "missed", "round": None,
                "total_rounds": len(rounds)}
    return None


def postseason_finish(winners, roster_id):
    """Deepest positively-confirmed winners-bracket finish for one
    team, for end-of-season recounts (My Season Wrapped).

    Returns None when the winners bracket does not positively contain
    the team at all. Otherwise a dict:

    - ``deepest_round`` / ``total_rounds``: the deepest round the team
      is confirmed to have played in (direct slot, or a slot resolved
      through a decided feeder match), and the bracket's round count.
    - ``final_known``: the bracket's final is positively identified
      (the last round's lone match, or its p == 1 match) -- the same
      identification postseason_card_info requires before naming
      rounds. Semifinal / finalist / champion are only ever read when
      this is True; on a partially materialized bracket they stay
      False and the caller may only claim the playoff appearance.
    - ``semifinalist``: confirmed in the semifinal round or the final.
    - ``finalist``: confirmed in the final match itself.
    - ``champion``: the identified final is decided and names the
      team as its winner.

    Fail-closed throughout (Kaedon, 2026-12-21): placement games are
    excluded exactly as in postseason_card_info (p == 1 stays: it IS
    the final), an appearance only in an undecided feeder spec is not
    an appearance, and nothing is inferred from absence.
    """
    if roster_id is None:
        return None
    rid = str(roster_id)
    matches = [b for b in (winners or []) if isinstance(b, dict)]
    matches = [b for b in matches
               if (b.get("p") is None or b.get("p") == 1)
               and not b.get("placement_family")]
    if not matches:
        return None

    def _round(b):
        try:
            return int(b.get("r"))
        except (TypeError, ValueError):
            return None

    rounds = sorted({r for r in (_round(b) for b in matches)
                     if r is not None})
    if not rounds:
        return None
    by_mid = {}
    for b in matches:
        if b.get("m") is not None:
            by_mid[str(b.get("m"))] = b

    def _resolve(b, side):
        v = b.get(side)
        if v is not None:
            return str(v)
        spec = b.get(f"{side}_from")
        if isinstance(spec, dict):
            for key in ("w", "l"):
                if spec.get(key) is not None:
                    feed = by_mid.get(str(spec.get(key)))
                    if feed is not None and feed.get(key) is not None:
                        return str(feed.get(key))
        return None

    mine = [b for b in matches
            if rid in (_resolve(b, "t1"), _resolve(b, "t2"))]
    if not mine:
        return None
    total = len(rounds)
    deepest = max(_round(b) for b in mine if _round(b) is not None)

    final = bracket_final_match(matches)
    if final is None:
        for b in matches:
            if _round(b) == rounds[-1] and b.get("p") == 1:
                final = b
                break
    final_known = final is not None and _round(final) == rounds[-1]

    champion = False
    finalist = False
    semifinalist = False
    if final_known:
        finalist = rid in (_resolve(final, "t1"), _resolve(final, "t2"))
        w = final.get("w")
        champion = w is not None and str(w) == rid
        # The semifinal is the round before the final; reaching the
        # final itself also proves the semifinal in any bracket that
        # has one (total >= 2). A one-round bracket has no semifinal.
        semifinalist = total >= 2 and deepest >= total - 1
    return {
        "confirmed": True,
        "deepest_round": deepest,
        "total_rounds": total,
        "final_known": bool(final_known),
        "semifinalist": semifinalist,
        "finalist": finalist,
        "champion": champion,
    }


def confirmed_placement_finish(winners, losers, roster_id, n_teams=None):
    """One team's CONFIRMED final placement (1-based int) from the two
    brackets, or None when the brackets do not positively decide it.

    Fail-closed throughout (Kaedon, 2026-12-30): a place is read only
    from a DECIDED match that names the team -- never from regular
    season standings order, never from absence, never from an
    undecided or ambiguous match. Reads, in order:

    - Winners bracket final (its ``p == 1`` match, or the lone
      last-round match when no ``p`` is set): winner -> 1, loser -> 2.
    - Winners bracket placement matches (``p`` set, ``p != 1``):
      winner -> ``p``, loser -> ``p + 1``. A duplicated ``p`` or a
      team appearing in two placement matches is ambiguous -> None.
    - Losers bracket final (``p == 1`` / lone final match): its LOSER
      is last place -> ``n_teams`` (None when ``n_teams`` is not
      given). Its winner is NOT last (they won the toilet bowl), so
      they get no place from this match.

    Anything else -- team absent, match undecided, final not
    positively identified -- returns None.
    """
    if roster_id is None:
        return None
    rid = str(roster_id)

    def _place(b):
        p = b.get("p")
        if p is None:
            return None
        try:
            return int(p)
        except (TypeError, ValueError):
            return None

    def _prepare(bracket):
        matches = [b for b in (bracket or []) if isinstance(b, dict)]
        by_mid = {}
        for b in matches:
            if b.get("m") is not None:
                by_mid[str(b.get("m"))] = b
        return matches, by_mid

    def _resolve(b, side, by_mid):
        v = b.get(side)
        if v is not None:
            return str(v)
        spec = b.get(f"{side}_from")
        if isinstance(spec, dict):
            for key in ("w", "l"):
                if spec.get(key) is not None:
                    feed = by_mid.get(str(spec.get(key)))
                    if feed is not None and feed.get(key) is not None:
                        return str(feed.get(key))
        return None

    def _in(b, by_mid):
        return rid in (_resolve(b, "t1", by_mid),
                       _resolve(b, "t2", by_mid))

    def _decided(b):
        return b.get("w") is not None and b.get("l") is not None

    def _is_winner(b):
        return b.get("w") is not None and str(b.get("w")) == rid

    def _final_of(matches, by_mid):
        """(final_match, ambiguous) -- the bracket's final: its lone
        p == 1 match when one exists, else the lone last-round match
        among the non-placement matches (bracket_final_match)."""
        p1 = [b for b in matches if _place(b) == 1]
        if len(p1) == 1:
            return p1[0], False
        if len(p1) > 1:
            return None, any(_in(b, by_mid) for b in p1)
        main = [b for b in matches
                if _place(b) is None or _place(b) == 1]
        return bracket_final_match(main), False

    # ---- Winners bracket: final, then placement matches. ----
    w_matches, w_mid = _prepare(winners)
    if w_matches:
        final, ambiguous = _final_of(w_matches, w_mid)
        if ambiguous:
            return None
        if final is not None and _in(final, w_mid) and _decided(final):
            return 1 if _is_winner(final) else 2
        by_place: Dict[int, list] = {}
        for b in w_matches:
            p = _place(b)
            if p is not None and p != 1:
                by_place.setdefault(p, []).append(b)
        hits = []
        for p, group in by_place.items():
            mine = [b for b in group if _in(b, w_mid)]
            if not mine:
                continue
            if len(group) != 1 or len(mine) != 1:
                return None  # duplicated p / split appearance
            b = mine[0]
            if not _decided(b):
                return None  # named in a placement game, not decided
            hits.append(p if _is_winner(b) else p + 1)
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None

    # ---- Losers bracket: only its final, and only its loser. ----
    l_matches, l_mid = _prepare(losers)
    if l_matches:
        final, ambiguous = _final_of(l_matches, l_mid)
        if ambiguous:
            return None
        if final is not None and _in(final, l_mid) and _decided(final):
            if not _is_winner(final):
                # Lost the toilet-bowl final: last place, statable
                # only when the field size is known.
                try:
                    return int(n_teams) if n_teams else None
                except (TypeError, ValueError):
                    return None
            return None  # won the losers final: not last place
    return None


def _placement_ordinal(n):
    n = int(n)
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def confirmed_placement_game(winners, losers, roster_id, n_teams=None):
    """The DECIDED bracket match that fixed one team's confirmed
    placement, for the Season in Review card's playoffs block.

    Returns None unless ``confirmed_placement_finish`` confirms a
    place AND the deciding match itself is positively identified
    under the same fail-closed discipline (decided match naming the
    team; duplicated placement ``p`` or a split appearance is
    ambiguous -> None). On success a dict:

    - ``finish``: the confirmed 1-based place (same value
      ``confirmed_placement_finish`` returns).
    - ``label``: "Championship" (winners final), "{p} Place Game"
      (winners placement match), or "Last Place Game" (losers final).
    - ``won``: the team won the deciding match.
    - ``opponent_rid``: the other team's roster id (str), resolved
      through decided feeder specs when the slot names one.
    - ``round``: the match's bracket round (int) or None.

    Scores are NOT read here (bracket entries carry none); the
    caller derives them from the weekly table for the game's weeks.
    """
    finish = confirmed_placement_finish(winners, losers, roster_id,
                                        n_teams)
    if finish is None or roster_id is None:
        return None
    rid = str(roster_id)

    def _place(b):
        p = b.get("p")
        if p is None:
            return None
        try:
            return int(p)
        except (TypeError, ValueError):
            return None

    def _prepare(bracket):
        matches = [b for b in (bracket or []) if isinstance(b, dict)]
        by_mid = {}
        for b in matches:
            if b.get("m") is not None:
                by_mid[str(b.get("m"))] = b
        return matches, by_mid

    def _resolve(b, side, by_mid):
        v = b.get(side)
        if v is not None:
            return str(v)
        spec = b.get(f"{side}_from")
        if isinstance(spec, dict):
            for key in ("w", "l"):
                if spec.get(key) is not None:
                    feed = by_mid.get(str(spec.get(key)))
                    if feed is not None and feed.get(key) is not None:
                        return str(feed.get(key))
        return None

    def _game(b, by_mid, label):
        t1 = _resolve(b, "t1", by_mid)
        t2 = _resolve(b, "t2", by_mid)
        opp = t2 if t1 == rid else t1 if t2 == rid else None
        if opp is None:
            return None
        try:
            rnd = int(b.get("r"))
        except (TypeError, ValueError):
            rnd = None
        return {
            "finish": finish,
            "label": label,
            "won": b.get("w") is not None and str(b.get("w")) == rid,
            "opponent_rid": opp,
            "round": rnd,
        }

    def _final_of(matches, by_mid):
        p1 = [b for b in matches if _place(b) == 1]
        if len(p1) == 1:
            return p1[0], False
        if len(p1) > 1:
            return None, any(
                rid in (_resolve(b, "t1", by_mid),
                        _resolve(b, "t2", by_mid)) for b in p1)
        main = [b for b in matches
                if _place(b) is None or _place(b) == 1]
        return bracket_final_match(main), False

    # ---- Winners bracket: final, then placement matches. ----
    w_matches, w_mid = _prepare(winners)
    if w_matches:
        final, ambiguous = _final_of(w_matches, w_mid)
        if ambiguous:
            return None
        if (final is not None and final.get("w") is not None
                and final.get("l") is not None
                and rid in (_resolve(final, "t1", w_mid),
                            _resolve(final, "t2", w_mid))):
            return _game(final, w_mid, "Championship")
        by_place: Dict[int, list] = {}
        for b in w_matches:
            p = _place(b)
            if p is not None and p != 1:
                by_place.setdefault(p, []).append(b)
        hits = []
        for p, group in by_place.items():
            mine = [b for b in group
                    if rid in (_resolve(b, "t1", w_mid),
                               _resolve(b, "t2", w_mid))]
            if not mine:
                continue
            if len(group) != 1 or len(mine) != 1:
                return None
            b = mine[0]
            if b.get("w") is None or b.get("l") is None:
                return None
            hits.append((p, b))
        if len(hits) == 1:
            p, b = hits[0]
            return _game(b, w_mid, f"{_placement_ordinal(p)} Place Game")
        if len(hits) > 1:
            return None

    # ---- Losers bracket: only its final, and only its loser. ----
    l_matches, l_mid = _prepare(losers)
    if l_matches:
        final, ambiguous = _final_of(l_matches, l_mid)
        if ambiguous:
            return None
        if (final is not None and final.get("w") is not None
                and final.get("l") is not None
                and str(final.get("l")) == rid
                and rid in (_resolve(final, "t1", l_mid),
                            _resolve(final, "t2", l_mid))):
            return _game(final, l_mid, "Last Place Game")
    return None


def _infer_field(
    seed_ids: List[int],
    actual: List[Dict[str, Any]],
    stated_playoff_teams: Any,
) -> List[int]:
    """The playoff field (a prefix of the seed order), inferred from
    the served first-round games, or [] when no size qualifies.

    A size qualifies when no first-round game crosses its boundary
    (one team in, one out) and the games inside it number exactly the
    standard first-round game count for that field size -- the field
    minus its byes, halved. The stated size is preferred when it
    qualifies (it is the resolved format on leagues that have one);
    otherwise the smallest qualifying size is used. No qualifier
    returns [] and the caller keeps the unpruned games: pruning by a
    guessed field could drop real winners games, which is worse than
    serving consolation games alongside them.
    """
    if len(seed_ids) < 2 or not actual:
        return []
    pos = {rid: i for i, rid in enumerate(seed_ids)}
    first_round = min(g.get("r") for g in actual if g.get("r") is not None)
    games = []
    for g in actual:
        if g.get("r") != first_round:
            continue
        try:
            a, b = int(g.get("t1")), int(g.get("t2"))
        except (TypeError, ValueError):
            continue
        if a in pos and b in pos:
            games.append((pos[a], pos[b]))
    if not games:
        return []
    import math
    qualifying = []
    for f in range(2, len(seed_ids) + 1):
        inside = 0
        crossed = False
        for ia, ib in games:
            ina, inb = ia < f, ib < f
            if ina != inb:
                crossed = True
                break
            if ina:
                inside += 1
        if crossed:
            continue
        size = 1 << int(math.ceil(math.log2(f)))
        playing = f - (size - f)  # field minus its byes
        if playing >= 2 and playing % 2 == 0 and inside == playing // 2:
            qualifying.append(f)
    if not qualifying:
        return []
    try:
        stated = int(stated_playoff_teams or 0)
    except (TypeError, ValueError):
        stated = 0
    if stated in qualifying:
        return seed_ids[:stated]
    # Otherwise the smallest qualifying size: a larger one can only
    # also qualify when nothing outside the true field was served
    # (no consolation games to exclude), and the true field is the
    # smallest prefix the served games respect -- a smaller false
    # positive would need a first-round game pairing two top seeds
    # against each other, which no bracket format does.
    return seed_ids[:qualifying[0]]


def derive_or_project_bracket(
    *,
    matchups_by_week: Optional[Dict[Any, Sequence[dict]]] = None,
    playoff_week_start: int = 15,
    seed_roster_ids: Optional[Sequence[Any]] = None,
    playoff_teams: int = 6,
    kind: str = "winners",
    weeks_per_round: int = 1,
) -> List[Dict[str, Any]]:
    """Prefer real playoff-week games; otherwise project the full bracket.

    The projection must be the COMPLETE bracket (build_full_bracket), not
    just the first round: a first-round-only projection drops the bye
    seeds from every match, so the Playoff Picture renderer counted only
    the first-round teams as the playoff field (a 6-team field read as
    "4 playoff teams") and labelled its lone round "Finals".

    ``weeks_per_round`` (default 1) is forwarded to
    ``derive_bracket_from_matchups``: at 2, real games are grouped into
    two-week rounds with aggregate scoring and one winner per round.
    """
    actual = derive_bracket_from_matchups(
        matchups_by_week or {}, playoff_week_start, kind=kind,
        seed_order=seed_roster_ids, weeks_per_round=weeks_per_round,
    )
    if actual:
        # Providers schedule EVERY team during playoff weeks on some
        # platforms (Fleaflicker consolation games), so the raw
        # derivation can read the whole league as the playoff field --
        # the structural filter in _winners_bracket_only only prunes
        # once a completed final identifies the winners chain, which
        # is exactly what does not exist yet when the bracket is first
        # served. Prune by the field instead, but infer the field
        # structurally: the stated playoff size is NOT trusted on its
        # own (Fleaflicker/MFL adapters default it to 6 unverified --
        # pruning 92916 by 6 would drop real quarterfinals, since its
        # true field is 8). A field size is believed only when the
        # served first-round games respect it: no game crosses the
        # prefix boundary in seed order, and the games inside it are
        # exactly the standard first-round count for that field (the
        # rest got byes). The stated size wins when it qualifies;
        # otherwise the smallest qualifying size is used; with none,
        # the games pass through unpruned, as before.
        seed_ids: List[int] = []
        for raw in seed_roster_ids or []:
            try:
                seed_ids.append(int(raw))
            except (TypeError, ValueError):
                continue
        field = _infer_field(seed_ids, actual, playoff_teams)
        if field:
            field_set = set(field)
            seed_set = set(seed_ids)

            def _is_consolation(g):
                for side in ("t1", "t2"):
                    try:
                        rid = int(g.get(side))
                    except (TypeError, ValueError):
                        continue
                    if rid in seed_set and rid not in field_set:
                        return True
                return False

            pruned = [g for g in actual if not _is_consolation(g)]
            if pruned:
                merged = complete_bracket_with_games(field, pruned)
                return merged if merged is not None else pruned
            # Every served game was a consolation game: fall through
            # to the projection below rather than serving them as the
            # winners bracket.
        else:
            return actual
    if str(kind or "winners").lower() != "winners":
        return []
    # seed_roster_ids arrives in standings order and may hold the whole
    # league; the playoff field is only its first ``playoff_teams`` ids.
    try:
        n = int(playoff_teams or 0)
    except (TypeError, ValueError):
        n = 0
    seeds = list(seed_roster_ids or [])
    if n > 0:
        seeds = seeds[:n]
    if len(seeds) < 2:
        return []
    return build_full_bracket(seeds)


# ======================================================================
# From utils/playoff_picture.py
# ======================================================================

"""Playoff picture: clinch / elimination / seeding math for a fantasy league.

Pure and dependency-free so it can be unit-tested in isolation. The caller
gathers the inputs (records, playoff size, regular-season length) from league
context and feeds them in; this module decides each team's playoff status.

Model
-----
Wins-based with points-for (PF) as the seeding tiebreaker, which matches the
standings sort. Clinch and elimination use *safe* sufficient conditions built
on each team's win floor (loses out) and ceiling (wins out):

- ``eliminated``  when at least ``playoff_spots`` teams already have more wins
  than this team can still reach. Those teams finish above it in every outcome.
- ``clinched``    when fewer than ``playoff_spots`` other teams can even reach
  this team's win floor. It is then top-N no matter what.

Both conditions never fire incorrectly (a team is never wrongly told it is in
or out); at worst a genuinely-decided team is left as "bubble" a week longer
than a full schedule-enumeration would. That trade — correctness over
aggressiveness — is deliberate, since a wrong "ELIMINATED" tag is the one
mistake this feature cannot make.
"""


# Status values, ordered best → worst.
BYE = "bye"
CLINCHED = "clinched"
IN = "in"
BUBBLE = "bubble"
ELIMINATED = "eliminated"


def bye_count(playoff_spots: int) -> int:
    """First-round byes for a standard single-elimination bracket: the seeds
    that skip round one. 6→2, 4→0, 8→0, 7→1, and so on (next power of two minus
    the field)."""
    if playoff_spots < 2:
        return 0
    nxt = 1 << (playoff_spots - 1).bit_length()   # smallest power of 2 ≥ spots
    return nxt - playoff_spots


# _ordinal imported from utils.core (cleanup Batch 1 dedup).


def _games_back(w_ref: int, l_ref: int, w: int, l: int) -> float:
    """Standard games-back: average of the win gap and the loss gap."""
    return ((w_ref - w) + (l - l_ref)) / 2.0


def compute_playoff_picture(
    teams: List[Dict[str, Any]],
    playoff_spots: int,
    total_regular_weeks: int,
    bye_spots: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return the teams sorted by seed, each annotated with playoff status.

    ``teams``: dicts with ``id``, ``name``, ``wins``, ``losses`` and optionally
    ``ties``, ``pf``, ``division``, and ``div_record`` (a ``(w, l, t)`` record
    vs division opponents; seeding breaks overall-record ties by division
    win% before PF, matching the standings tables). ``total_regular_weeks`` is the number of
    regular-season games each team plays (``playoff_week_start - 1``).
    ``bye_spots`` defaults to the standard bracket byes for ``playoff_spots``.

    When 2+ distinct ``division`` ids are present, seeding follows division
    winners then wild cards (same rule as playoff scenarios / standings).

    Each returned dict adds: ``seed``, ``status`` (one of the module constants),
    ``games_left``, ``max_wins``, ``games_back`` (from the playoff line, ≥ 0),
    ``controls_own_fate`` (winning out clinches a berth) and ``scenario`` (a
    short, factual line, or ``None``).
    """
    if bye_spots is None:
        bye_spots = bye_count(playoff_spots)

    ts = []
    for t in teams:
        w = int(t.get("wins", 0) or 0)
        l = int(t.get("losses", 0) or 0)
        ti = int(t.get("ties", 0) or 0)
        played = w + l + ti
        gl = max(0, int(total_regular_weeks) - played)
        try:
            div = int(t.get("division") or 0)
        except (TypeError, ValueError):
            div = 0
        ts.append({
            "id": t.get("id"),
            "name": t.get("name", ""),
            "wins": w, "losses": l, "ties": ti,
            "pf": float(t.get("pf", 0.0) or 0.0),
            "division": div,
            "div_record": t.get("div_record"),
            "games_left": gl,
            "max_wins": w + gl,
        })


    use_div = len({t["division"] for t in ts if t["division"]}) >= 2
    # Seed by wins/PF, or division winners + wild cards when divisions exist.
    order = playoff_seed_order(ts)
    ts = [ts[i] for i in order]
    for i, t in enumerate(ts):
        t["seed"] = i + 1

    n = len(ts)
    spots = min(playoff_spots, n)

    def _threats(floor: int, self_id) -> int:
        """Teams (other than self) that can reach `floor` wins — i.e. could tie
        or pass a team sitting on `floor`. Used for the safe clinch test."""
        return sum(1 for o in ts if o["id"] != self_id and o["max_wins"] >= floor)

    def _locked_above(ceiling: int, self_id) -> int:
        """Teams that already have more wins than `ceiling` — locked above a team
        whose best case is `ceiling`. Used for the safe elimination test."""
        return sum(1 for o in ts if o["id"] != self_id and o["wins"] > ceiling)

    def _in_under(win_map: Dict[Any, int], self_id) -> bool:
        """Whether ``self_id`` is inside the playoff field under ``win_map``
        wins, using the same seeding rules as the live standings."""
        hypo = []
        for o in ts:
            hypo.append({
                "wins": win_map.get(o["id"], o["wins"]),
                "ties": o["ties"],
                "pf": o["pf"],
                "pa": 0.0,
                "division": o["division"],
                "div_record": o.get("div_record"),
                "id": o["id"],
            })
        seeds = assign_playoff_seeds(hypo)
        for i, o in enumerate(hypo):
            if o["id"] == self_id:
                return seeds[i] <= spots
        return False

    # Wins at the playoff line, for games-back and comfort.
    cut_in_wins = ts[spots - 1]["wins"] if spots >= 1 else 0
    cut_in_losses = ts[spots - 1]["losses"] if spots >= 1 else 0
    first_out = ts[spots] if n > spots else None

    for t in ts:
        if use_div:
            # Safe clinch / elim under division seeding: win-out / lose-out
            # snapshots re-seeded the same way the standings page does.
            best_wins = {o["id"]: (o["max_wins"] if o["id"] == t["id"] else o["wins"])
                         for o in ts}
            worst_wins = {o["id"]: (o["wins"] if o["id"] == t["id"] else o["max_wins"])
                         for o in ts}
            even_wins = {o["id"]: o["max_wins"] for o in ts}
            clinched_playoff = _in_under(worst_wins, t["id"])
            eliminated = not _in_under(best_wins, t["id"])
            controls = _in_under(even_wins, t["id"]) and not clinched_playoff
            # Bye clinch: win floor still locks a top-``bye_spots`` seed under
            # division rules when every rival wins out against this team's floor.
            if bye_spots > 0:
                bye_worst = {o["id"]: (o["wins"] if o["id"] == t["id"] else o["max_wins"])
                             for o in ts}
                hypo = [{"wins": bye_worst[o["id"]], "ties": o["ties"], "pf": o["pf"],
                         "division": o["division"], "div_record": o.get("div_record"),
                         "id": o["id"]} for o in ts]
                seeds = assign_playoff_seeds(hypo)
                self_seed = next(seeds[i] for i, o in enumerate(hypo) if o["id"] == t["id"])
                clinched_bye = self_seed <= bye_spots
            else:
                clinched_bye = False
        else:
            clinched_playoff = _threats(t["wins"], t["id"]) < spots
            clinched_bye = bye_spots > 0 and _threats(t["wins"], t["id"]) < bye_spots
            eliminated = _locked_above(t["max_wins"], t["id"]) >= spots
            # Would winning out guarantee a berth?
            controls = _threats(t["max_wins"], t["id"]) < spots and not clinched_playoff

        inside = t["seed"] <= spots
        if inside:
            ref = first_out
            gb = _games_back(t["wins"], t["losses"], ref["wins"], ref["losses"]) if ref else float(t["games_left"])
        else:
            gb = _games_back(cut_in_wins, cut_in_losses, t["wins"], t["losses"])
        t["games_back"] = round(max(0.0, gb), 1)
        t["controls_own_fate"] = bool(controls)

        if clinched_bye:
            t["status"] = BYE
        elif clinched_playoff:
            t["status"] = CLINCHED
        elif eliminated:
            t["status"] = ELIMINATED
        elif inside and t["games_back"] > 1:
            t["status"] = IN
        else:
            t["status"] = BUBBLE

        t["scenario"] = _scenario(t, spots, bye_spots, inside)

    return ts


def _scenario(t: Dict[str, Any], spots: int, bye_spots: int, inside: bool) -> Optional[str]:
    st = t["status"]
    if st in (BYE, CLINCHED, ELIMINATED):
        return None
    if t["games_left"] <= 0:
        return None
    if t["controls_own_fate"]:
        return "Win out and you're in."
    if inside:
        return f"Holds the {_ordinal(t['seed'])} seed, but it isn't safe yet."
    gb = t["games_back"]
    gb_txt = "level with" if gb <= 0 else f"{gb:g} back of"
    return f"{gb_txt} the last playoff spot with {t['games_left']} to play."


# ======================================================================
# From utils/all_play.py
# ======================================================================

"""All-play / luck analysis for standings.

Pure computation so it can be unit-tested without the app. Given each finalized
week's scores per team, computes:

  - all-play record: your W-L if you had played every other team every week
    (immune to who your actual opponent was), and the derived all-play win %.
  - expected wins: all_play_pct * games played -- how many wins your scoring
    "deserved" against an average schedule.
  - luck delta: actual wins minus expected wins. Positive = luckier than your
    scoring warranted; negative = unlucky.
  - expected seed: standings rank by all-play (1 = best), vs the real seed.

Ties within a week are split (0.5 win / 0.5 loss vs each equal-scoring team),
so all-play wins can be fractional.
"""
import math


def all_play_analysis(
    weekly_scores: Dict[int, Dict[str, float]],
    actual_wins: Dict[str, float],
) -> Dict[str, dict]:
    """
    Args:
        weekly_scores: {week: {team: score}} for finalized weeks only.
        actual_wins: {team: actual head-to-head wins so far} (ties count 0.5).

    Returns {team: {
        all_play_wins, all_play_losses, all_play_pct, games,
        expected_wins, actual_wins, luck_delta, expected_seed, actual_rank
    }} for every team seen. Empty dict when there are no weeks.
    """
    # Normalize defensively.  Callers normally do this while constructing the
    # weekly map, but this public helper should never compare NaN/inf (whose
    # ordering semantics would silently turn bad input into losses or ties).
    valid_weeks: Dict[int, Dict[str, float]] = {}
    for week, scores in (weekly_scores or {}).items():
        clean = {}
        for team, score in (scores or {}).items():
            try:
                value = float(score)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value):
                clean[team] = value
        # All-play has no meaning without an opponent comparison.
        if len(clean) >= 2:
            valid_weeks[week] = clean

    # Collect the full team set across valid weeks (a team missing from one
    # week, e.g. a bye in odd leagues, is simply not scored that week).
    teams = set()
    for wk in valid_weeks.values():
        teams.update(wk.keys())
    if not teams:
        return {}

    ap_wins = {t: 0.0 for t in teams}
    ap_losses = {t: 0.0 for t in teams}
    weeks_played = {t: 0 for t in teams}

    for wk in valid_weeks.values():
        rows = list(wk.items())
        for t, s in rows:
            weeks_played[t] += 1
            for u, s2 in rows:
                if u == t:
                    continue
                if s > s2:
                    ap_wins[t] += 1.0
                elif s < s2:
                    ap_losses[t] += 1.0
                else:  # tie: split
                    ap_wins[t] += 0.5
                    ap_losses[t] += 0.5

    out: Dict[str, dict] = {}
    for t in teams:
        w, l = ap_wins[t], ap_losses[t]
        total = w + l
        pct = (w / total) if total > 0 else 0.0
        games = weeks_played[t]
        exp_w = pct * games
        try:
            act_w = float(actual_wins[t])
            if not math.isfinite(act_w):
                raise ValueError("non-finite actual wins")
        except (KeyError, TypeError, ValueError, OverflowError):
            act_w = None
        out[t] = {
            "all_play_wins": round(w, 1),
            "all_play_losses": round(l, 1),
            "all_play_pct": round(pct, 4),
            "games": games,
            "expected_wins": round(exp_w, 1),
            "actual_wins": act_w,
            "luck_delta": round(act_w - exp_w, 1) if act_w is not None else None,
        }

    # Expected seed: rank by all-play pct (desc), tie-broken by all-play wins.
    order = sorted(out.keys(), key=lambda t: (-out[t]["all_play_pct"], -out[t]["all_play_wins"]))
    for i, t in enumerate(order):
        out[t]["expected_seed"] = i + 1

    # Actual seed: rank by actual wins (desc). Only meaningful as a comparison
    # point; the caller usually already has the real standings order.
    order_actual = sorted(
        (t for t in out if out[t]["actual_wins"] is not None),
        key=lambda t: -out[t]["actual_wins"],
    )
    for i, t in enumerate(order_actual):
        out[t]["actual_rank"] = i + 1

    return out


def luck_label(luck_delta: float, threshold: float = 1.0) -> str:
    """'Lucky' / 'Unlucky' / '' from a luck delta, with a neutral dead zone."""
    if luck_delta >= threshold:
        return "Lucky"
    if luck_delta <= -threshold:
        return "Unlucky"
    return ""


# ======================================================================
# From utils/seed_series.py
# ======================================================================

"""Weekly standings-seed series for the team modal's Seed Movement chart.

Pure computation (pandas only) so it can be unit-tested without the app.
Seed is the standings rank through each finalized week by cumulative
(wins, points-for), the same ordering used for week-over-week movement.
"""


def seed_series_for(df_weekly, owner) -> list:
    """Return [(week, seed)] for one owner across finalized weeks.

    Best-effort: any failure (or no usable data) returns [].
    """
    try:
        cols = getattr(df_weekly, "columns", [])
        fin = df_weekly[df_weekly["finalized"] == True] if "finalized" in cols else df_weekly
        if fin is None or fin.empty:
            return []
        if "win" not in cols or "points" not in cols:
            return []
        weeks = sorted(int(w) for w in fin["week"].unique())
        out = []
        for wk in weeks:
            sub = fin[fin["week"] <= wk]
            agg = (
                sub.groupby("owner")
                .agg(W=("win", "sum"), PF=("points", "sum"))
                .reset_index()
                .sort_values(by=["W", "PF"], ascending=[False, False])
                .reset_index(drop=True)
            )
            seeds = {str(r["owner"]): i + 1 for i, r in agg.iterrows()}
            s = seeds.get(str(owner))
            if s is not None:
                out.append((wk, s))
        return out
    except Exception:
        return []


# ======================================================================
# From utils/season_review.py
# ======================================================================

"""Per-team season-in-review summary.

Pure computation (no pandas/app imports) so it unit-tests cleanly. Given one
team's finalized weekly rows plus a few league-context numbers, it derives the
headline facts for a "Season in Review" card: record, scoring, best/worst week,
longest win streak, and the luck read (all-play record, luck delta, expected vs
actual seed) that the all-play analysis already produced.
"""



def season_review(
    weekly: List[dict],
    all_play_entry: Optional[dict] = None,
    finish_rank: Optional[int] = None,
    num_teams: Optional[int] = None,
    pf_rank: Optional[int] = None,
) -> Dict:
    """
    Args:
        weekly: finalized weekly rows for ONE team, each {week, points, win},
            where win is 1 (win), 0 (loss) or 0.5 (tie).
        all_play_entry: this team's entry from all_play_analysis (optional).
        finish_rank: the team's actual standings rank (1 = first).
        num_teams: league size.
        pf_rank: the team's rank by points-for (1 = most points).

    Returns {} when there are no finalized weeks, else a dict of review facts.
    """
    rows = [w for w in (weekly or []) if w.get("points") is not None]
    games = len(rows)
    if games == 0:
        return {}

    pts = [float(w.get("points") or 0) for w in rows]
    wins = sum(1 for w in rows if float(w.get("win") or 0) >= 1)
    ties = sum(1 for w in rows if 0 < float(w.get("win") or 0) < 1)
    losses = games - wins - ties

    # Best / worst scoring week.
    best = max(rows, key=lambda w: float(w.get("points") or 0))
    worst = min(rows, key=lambda w: float(w.get("points") or 0))

    # Longest win streak across the season (in week order).
    ordered = sorted(rows, key=lambda w: int(w.get("week") or 0))
    longest = cur = 0
    for w in ordered:
        if float(w.get("win") or 0) >= 1:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0

    out: Dict = {
        "games": games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
        "points_for": round(sum(pts), 1),
        "avg_points": round(sum(pts) / games, 1),
        "best_week": {"week": int(best.get("week") or 0), "points": round(float(best.get("points") or 0), 1)},
        "worst_week": {"week": int(worst.get("week") or 0), "points": round(float(worst.get("points") or 0), 1)},
        "longest_win_streak": longest,
        "finish_rank": finish_rank,
        "num_teams": num_teams,
        "pf_rank": pf_rank,
    }

    if all_play_entry:
        out["all_play_record"] = (
            f"{all_play_entry.get('all_play_wins', 0):.0f}-{all_play_entry.get('all_play_losses', 0):.0f}"
        )
        out["luck_delta"] = all_play_entry.get("luck_delta")
        out["expected_seed"] = all_play_entry.get("expected_seed")

    return out


# ======================================================================
# From utils/history_seasons.py
# ======================================================================

"""Pure history-season selection helper.

Extracted from app.py so the default-season logic can be unit-tested without
the pandas/DB stack. (The cached, league-chain-traversing
``get_available_history_seasons`` stays in app.py; only this pure selector moves.)
"""



def get_default_history_season(available_seasons: List[int], current_season: int) -> int:
    """
    Default to the most recent completed season, not the current season.
    If there is no prior season, fall back to the newest available season.
    """
    available = sorted({int(s) for s in available_seasons if s}, reverse=True)
    if not available:
        return int(current_season)

    past = [s for s in available if s < int(current_season)]
    if past:
        return past[0]

    return available[0]


# ======================================================================
# League-median game (Sleeper ``league_average_match``)
# ======================================================================

"""Weekly game against the league median score.

Leagues with ``league_average_match`` on play an extra game each week versus
the league median. Sleeper's official roster records include that game, so
computed records must add it too or they disagree with the official ones.
Streaks stay head-to-head only: median/head-to-head ordering inside a week is
ambiguous, so that is out of scope. Division records also stay head-to-head
only, matching Sleeper.
"""

from statistics import median as _median_of


def median_match_enabled(settings) -> bool:
    """True when the league plays a weekly game vs the league median.

    Sleeper stores this as ``settings.league_average_match`` (1/0). Accepts
    1, "1" and True. Any Mapping is fine; garbage fails closed to False.
    """
    try:
        raw = settings.get("league_average_match") if isinstance(settings, Mapping) else None
    except Exception:
        return False
    if raw is True or raw == 1:
        return True
    if isinstance(raw, str) and raw.strip().lower() in ("1", "true", "yes"):
        return True
    return False


def median_game_outcomes(df) -> List[dict]:
    """Per-week median-game outcome for each row of a weekly frame.

    Returns dicts with owner, roster_id, week and outcome ("W", "L" or "T")
    against that week's median of points. Uses statistics.median. Weeks with
    no usable scores are skipped. The frame is expected to be finalized-only;
    filtering is the caller's job.
    """
    if df is None or getattr(df, "empty", True):
        return []
    try:
        cols = set(df.columns)
    except Exception:
        return []
    if not {"week", "points"} <= cols:
        return []
    out: List[dict] = []
    for week, grp in df.groupby("week"):
        pts: List[float] = []
        for p in grp["points"]:
            try:
                v = float(p)
            except (TypeError, ValueError):
                continue
            if v == v:  # drop NaN without importing math
                pts.append(v)
        if not pts:
            continue
        med = _median_of(pts)
        for row in grp.itertuples():
            try:
                v = float(row.points)
            except (TypeError, ValueError):
                continue
            if v != v:
                continue
            outcome = "W" if v > med else ("L" if v < med else "T")
            out.append({
                "owner": getattr(row, "owner", None),
                "roster_id": getattr(row, "roster_id", None),
                "week": week,
                "outcome": outcome,
            })
    return out
