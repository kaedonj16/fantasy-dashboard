"""
Public SEO / landing pages.

Routes:
    /dynasty-trade-value-chart
    /top-movers
    /compare
    /<platform>/<season>/<league_id>/compare
    /rankings/dynasty[-qb|-rb|-wr|-te]
    /rankings/rest-of-season[-qb|-rb|-wr|-te|-def|-k]
    /player/<slug>[/trade-value]
    /breakouts   (guest)
    /prospects   (guest)

Extracted from app.py to reduce monolith size. These are all public, GET-only
marketing/landing pages that render via app.render_page.

Dependencies on app.py internals (render_page, page_players,
get_model_value_table_cached, _displayed_value_map, get_player_slug_index,
get_nfl_state, get_player_value_history, age_from_bday, page_breakouts,
page_prospects) are resolved through the lazy shims below rather than a top-level
``from app import ...`` so importing this module during app start-up does not
trigger a circular import -- the real functions are only fetched when a request
is actually served.
"""
from __future__ import annotations

import html
import logging
from datetime import datetime

from flask import Blueprint, jsonify, redirect, request, session

logger = logging.getLogger(__name__)

seo_pages_bp = Blueprint("seo_pages", __name__)


def _espn_headshot_from_meta(meta) -> str:
    """Canonical ESPN headshot URL for a players_index entry, or "".

    Stored espnHeadshot wins; otherwise build the full URL from the
    entry's espnID (most index entries, including all IDPs and newer
    rookie classes, carry an espnID but no stored URL string), exactly
    like routes/draft_db_bp._player_out."""
    meta = meta or {}
    url = str(meta.get("espnHeadshot") or "").strip()
    if url:
        return url
    espn_id = str(meta.get("espnID") or meta.get("espn_id") or "").strip()
    if espn_id:
        return f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"
    return ""


# ── Lazy shims to app.py internals (resolved at request time) ─────────────────

def render_page(*args, **kwargs):
    from app import render_page as _fn
    return _fn(*args, **kwargs)


def page_players(*args, **kwargs):
    from app import page_players as _fn
    return _fn(*args, **kwargs)


def get_model_value_table_cached(*args, **kwargs):
    from app import get_model_value_table_cached as _fn
    return _fn(*args, **kwargs)


def _displayed_value_map(*args, **kwargs):
    from app import _displayed_value_map as _fn
    return _fn(*args, **kwargs)


def get_player_slug_index(*args, **kwargs):
    from app import get_player_slug_index as _fn
    return _fn(*args, **kwargs)


def get_nfl_state(*args, **kwargs):
    from app import get_nfl_state as _fn
    return _fn(*args, **kwargs)


def get_player_value_history(*args, **kwargs):
    from app import get_player_value_history as _fn
    return _fn(*args, **kwargs)


def age_from_bday(*args, **kwargs):
    from app import age_from_bday as _fn
    return _fn(*args, **kwargs)


def _hires_headshot_url(*args, **kwargs):
    from app import _hires_headshot_url as _fn
    return _fn(*args, **kwargs)


def _public_player_ppg(player_id: str, season: int):
    """Completed-game PPG using the app's canonical weekly scoring path.

    Public pages use an explicitly labelled full-PPR baseline; personalized
    league scoring remains private to league pages.  Missing appearances stay
    ``None`` rather than becoming a fabricated zero.
    """
    from app import _load_season_weekly_points
    from utils.fantasy_scoring import completed_points_summary

    points = (_load_season_weekly_points(int(season), {"rec": 1.0}) or {}).get(
        str(player_id), []
    )
    summary = completed_points_summary(points)
    return (summary or {}).get("ppg")


def page_breakouts(*args, **kwargs):
    from app import page_breakouts as _fn
    return _fn(*args, **kwargs)


def page_prospects(*args, **kwargs):
    from app import page_prospects as _fn
    return _fn(*args, **kwargs)


# ── Dynasty Trade Value Chart ─────────────────────────────────────────────────

def _value_table_updated_label(rows) -> str | None:
    """Dated "Updated" stamp for the value pages, from the data itself.

    player_values.last_updated is stamped NOW() by the daily value build
    (data_building/build_daily_value_table.py), and every row the chart
    serves carries it via get_model_value_table_cached /
    load_current_values_from_db. The stamp is the newest such timestamp,
    formatted "%B %d, %Y" like the sibling boards (dynasty hub, ROS, top
    movers). Returns None when no row carries a usable timestamp, so the
    caller fails soft to no stamp rather than a render-time date that
    would claim a freshness the data may not have.
    """
    latest = None
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        lu = row.get("last_updated")
        if lu is None:
            continue
        if isinstance(lu, datetime):
            day = lu.date()
        else:
            try:
                day = datetime.fromisoformat(str(lu)).date()
            except ValueError:
                continue
        if latest is None or day > latest:
            latest = day
    if latest is None:
        return None
    return latest.strftime("%B %d, %Y")


@seo_pages_bp.route("/dynasty-trade-value-chart")
def dynasty_trade_value_chart():
    """Public dynasty trade value chart -- same UI as player rankings, with SEO-optimised metadata."""
    from datetime import datetime as _dt
    from dashboard_services.pages.dynasty_pages import build_chart_editorial_html
    # The stamp comes from the values themselves (newest player_values
    # last_updated in the table this page serves), the same dated
    # "Updated" line the sibling boards render. Fail-soft: no timestamp
    # in the data, no visible stamp, and the meta falls back to the
    # month/year form it carried before.
    try:
        updated_label = _value_table_updated_label(get_model_value_table_cached())
    except Exception:
        updated_label = None
    as_of = updated_label or _dt.now().strftime("%B %Y")
    year  = _dt.now().year
    return page_players(
        _title=f"Dynasty Fantasy Football Trade Value Chart {year} | BR Fantasy",
        _desc=(
            f"Updated {as_of}: real dynasty trade values for 1QB and Superflex leagues. "
            f"Sortable by position, age, and value. Use with the free Trade Calculator."
        ),
        _canonical="/dynasty-trade-value-chart",
        # AdSense Tier 3: chart-only editorial. page_players renders this
        # block solely when it is passed, so /players is unchanged.
        _extra_editorial=build_chart_editorial_html(),
        _updated_label=updated_label,
    )


# ── Top Movers (was Risers & Fallers) ─────────────────────────────────────────

# /risers-fallers extracted to routes/misc_api_bp.py

@seo_pages_bp.route("/top-movers")
def top_movers_page():
    """Weekly risers and fallers -- freshness content for SEO.

    ?format=dynasty|redraft (default dynasty) picks the value format: the
    redraft view reads the redraft history columns and is filtered/anchored
    on redraft displayed values. Redraft history only began accruing in
    late October 2026, so its longer windows are legitimately sparse.
    """
    from dashboard_services.pages.dynasty_pages import build_risers_fallers_body
    from data_building.player_value_history import get_top_movers
    # Timeframe toggle: 7 / 30 / 90 days. Clamp to the supported set so a hand-
    # typed ?days= can't push an unbounded window into the query.
    try:
        days = int(request.args.get("days", 7))
    except (ValueError, TypeError):
        days = 7
    if days not in (7, 30, 90):
        days = 7
    scoring_format = "redraft" if str(
        request.args.get("format", "dynasty")).strip().lower() == "redraft" else "dynasty"
    try:
        # Fetch a deep candidate pool, not just the 20 rows the board
        # shows: get_top_movers slices to `limit` with draft picks (and
        # K/DEF) still in the list, and the board's eligibility filter
        # only runs afterwards. When pick values swing hard (Dec 2026:
        # repriced ~3x in a week) the top 20 riser slots were ALL picks,
        # the filter dropped every one, and the dynasty risers board
        # rendered empty while fallers populated. The board builder
        # applies its filter first and only then takes its 20 rows.
        # get_top_movers runs the same single query whatever the limit
        # (it slices in Python) and is cached per snapshot date, so the
        # deeper fetch costs no extra DB work.
        movers = get_top_movers(days=days, limit=1000, min_baseline_value=5,
                                min_current_value=20.0, scoring_type=scoring_format,
                                current_values=_displayed_value_map(
                                    "1qb", scoring_type=scoring_format))
    except Exception:
        movers = {"risers": [], "fallers": []}

    from datetime import datetime as _dt
    from app import _session_signed_in
    date_label = _dt.now().strftime("%B %d, %Y")
    body = build_risers_fallers_body(movers, as_of_date=date_label,
                                     signed_in=_session_signed_in(),
                                     days=days, scoring_format=scoring_format)

    _win_label = {7: "week", 30: "30 days", 90: "90 days"}[days]
    _fmt_title = "Redraft" if scoring_format == "redraft" else "Dynasty"
    return render_page(
        f"{_fmt_title} Top Movers: {date_label} | BR Fantasy",
        None, "top-movers", body,
        description=(
            f"{_fmt_title} fantasy football risers and fallers over the last {_win_label} "
            f"({date_label}). Biggest trade value movers, act fast with the BR Fantasy "
            f"Trade Calculator."
        ),
        lite_js=True,
    )


# ── Player Comparison ─────────────────────────────────────────────────────────

def _compare_name_for_id(pid: str | None) -> str | None:
    """Resolve a player display name from an id via the cached value table."""
    if not pid:
        return None
    pid = str(pid).strip()
    try:
        for r in (get_model_value_table_cached() or []):
            if str(r.get("id")) == pid:
                return r.get("name")
    except Exception:
        pass
    return None


def _compare_popular_matchups(n_pairs: int = 5) -> str:
    """A few marquee matchups for the empty state.

    Pairs same-position, adjacent-in-value players (RB1 vs RB2, WR1 vs WR2, ...)
    rather than pairing the top players sequentially by overall value. Adjacent
    same-position players are the real "who's better" debates - same role,
    similar value - whereas a positional-blind 1st-vs-2nd-overall pairing can put
    a QB next to a WR, which is not a meaningful comparison.
    """
    try:
        table = get_model_value_table_cached() or []
    except Exception:
        table = []

    from collections import defaultdict
    by_pos: dict = defaultdict(list)
    for r in sorted(
        (x for x in table if x.get("id") and x.get("name") and (x.get("value") or 0) > 0),
        key=lambda r: float(r.get("value") or 0), reverse=True,
    ):
        pos = str(r.get("position") or "").upper()
        if pos in ("QB", "RB", "WR", "TE"):
            by_pos[pos].append(r)

    # Adjacent pairs within each position: (1,2), (3,4), (5,6) - the top few.
    pos_pairs: dict = {}
    for pos, players in by_pos.items():
        pos_pairs[pos] = [(players[i], players[i + 1])
                          for i in range(0, min(len(players) - 1, 6), 2)]

    # Interleave across positions so the row is varied (a QB debate, a RB debate,
    # a WR debate, a TE debate, then the next tier) instead of all one position.
    order = ["QB", "RB", "WR", "TE"]
    chips: list = []
    round_i = 0
    while len(chips) < n_pairs:
        added = False
        for pos in order:
            plist = pos_pairs.get(pos) or []
            if round_i < len(plist):
                a, b = plist[round_i]
                href = f"/compare?p1={a['id']}&p2={b['id']}"
                _cpos = html.escape(pos)
                chips.append(
                    f"<a class='compare-chip' href='{href}'>"
                    f"<span class='compare-chip-pos pos-{_cpos}'>{_cpos}</span>"
                    f"<span class='compare-chip-name'>{html.escape(str(a['name']))}</span>"
                    f"<span class='compare-chip-vs'>vs</span>"
                    f"<span class='compare-chip-name'>{html.escape(str(b['name']))}</span></a>"
                )
                added = True
                if len(chips) >= n_pairs:
                    break
        if not added:
            break
        round_i += 1
    return "".join(chips)


@seo_pages_bp.route("/api/compare/similar")
def api_compare_similar():
    """Same-position players closest in dynasty value to the given player.

    Powers the "similar players" suggestion chips on the compare page: once
    one player is picked, this returns the closest-valued real players at
    the same position so the user gets a meaningful "X or Y?" choice.
    """
    pid = str(request.args.get("player_id", "")).strip()
    try:
        limit = max(1, min(8, int(request.args.get("limit", 4))))
    except (TypeError, ValueError):
        limit = 4
    try:
        table = get_model_value_table_cached() or []
    except Exception:
        table = []
    me = next((r for r in table if str(r.get("id")) == pid), None)
    if not me:
        return jsonify({"players": []})
    pos = str(me.get("position") or "").upper()
    try:
        my_val = float(me.get("value") or 0)
    except (TypeError, ValueError):
        my_val = 0
    if pos not in ("QB", "RB", "WR", "TE") or my_val <= 0:
        return jsonify({"players": []})
    cands = []
    for r in table:
        if str(r.get("id")) == pid:
            continue
        if str(r.get("position") or "").upper() != pos:
            continue
        try:
            v = float(r.get("value") or 0)
        except (TypeError, ValueError):
            continue
        if v <= 0:
            continue
        cands.append((abs(v - my_val), r))
    cands.sort(key=lambda t: t[0])
    players = [
        {
            "player_id": str(r.get("id")),
            "name": r.get("name", ""),
            "position": str(r.get("position") or "").upper(),
            "team": r.get("team", ""),
            "value": r.get("value"),
        }
        for _, r in cands[:limit]
    ]
    return jsonify({"players": players})


@seo_pages_bp.route("/api/compare/trending")
def api_compare_trending():
    """Players appearing in the most real trades over the last 7 days.

    Backed by trade_intel_player_stats.trade_count_7d. Used for the
    "Trending" chips on the compare page empty state.
    """
    try:
        limit = max(1, min(12, int(request.args.get("limit", 6))))
    except (TypeError, ValueError):
        limit = 6
    rows = []
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT player_id, trade_count_7d FROM trade_intel_player_stats "
                "WHERE trade_count_7d > 0 ORDER BY trade_count_7d DESC LIMIT %s",
                (limit * 3,),
            )
            rows = cur.fetchall()
    except Exception:
        rows = []
    if not rows:
        return jsonify({"players": []})
    try:
        table = get_model_value_table_cached() or []
    except Exception:
        table = []
    by_id = {str(r.get("id")): r for r in table if r.get("id")}
    players = []
    for row in rows:
        pid = str(row["player_id"] if isinstance(row, dict) else row[0])
        n = row["trade_count_7d"] if isinstance(row, dict) else row[1]
        r = by_id.get(pid)
        if not r or not r.get("name"):
            continue
        if str(r.get("position") or "").upper() not in ("QB", "RB", "WR", "TE"):
            continue
        players.append({
            "player_id": pid,
            "name": r.get("name", ""),
            "position": str(r.get("position") or "").upper(),
            "team": r.get("team", ""),
            "trade_count_7d": n,
        })
        if len(players) >= limit:
            break
    return jsonify({"players": players})


def build_compare_page_body(popular_html: str = "", show_connect_cta: bool = True) -> str:
    """Shell for the standalone compare page. Client-driven: static/app.js's
    initComparePage wires the two pickers, reads any ?p1=&p2= deep link, and
    renders the comparison inline via renderCompareInline.

    show_connect_cta: the "Connect your league" banner is only for logged-out
    visitors. Signed-in managers (Google or Sleeper) already have league
    context, so showing it to them reads as a broken gate.
    """
    connect_cta = ""
    if show_connect_cta:
        connect_cta = """
          <div class="static-section" style="max-width:860px;margin:24px auto 0;text-align:center;">
            <a href="/auth/login" style="display:inline-block;padding:12px 28px;border-radius:8px;background:var(--accent);color:#fff;font-size:15px;font-weight:700;text-decoration:none;">Connect your league to compare your players</a>
            <p style="font-size:12px;color:var(--text-muted);margin-top:8px;">Free for your first league</p>
          </div>"""
    return f"""
    <div class="page-layout" data-page="compare">
      <main class="page-main">
        <div class="compare-page">
          <header class="compare-page-head">
            <h1 class="compare-page-title">Compare Players</h1>
          </header>
          <div class="compare-pickers">
            <div class="compare-picker">
              <label class="compare-pick-label">Player 1</label>
              <div class="compare-pick-field">
                <input type="text" class="compare-pick-input" id="cmpPick1" placeholder="Search a player or type WR1…" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="cmpResults1" aria-autocomplete="list" aria-label="Search player 1">
                <button type="button" class="compare-pick-clear" id="cmpClear1" aria-label="Clear player 1" hidden>&times;</button>
                <div class="compare-pick-results" id="cmpResults1" role="listbox"></div>
              </div>
              <div class="compare-tier-suggest" id="cmpSuggest1" hidden></div>
            </div>
            <div class="compare-vs" aria-hidden="true">VS</div>
            <div class="compare-picker">
              <label class="compare-pick-label">Player 2</label>
              <div class="compare-pick-field">
                <input type="text" class="compare-pick-input" id="cmpPick2" placeholder="Search a player or type WR1…" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="cmpResults2" aria-autocomplete="list" aria-label="Search player 2">
                <button type="button" class="compare-pick-clear" id="cmpClear2" aria-label="Clear player 2" hidden>&times;</button>
                <div class="compare-pick-results" id="cmpResults2" role="listbox"></div>
              </div>
              <div class="compare-tier-suggest" id="cmpSuggest2" hidden></div>
            </div>
            <div class="compare-vs compare-vs-opt" aria-hidden="true" hidden>VS</div>
            <div class="compare-picker compare-picker-opt" hidden>
              <label class="compare-pick-label">Player 3 <span class="compare-pick-opt">optional</span></label>
              <div class="compare-pick-field">
                <input type="text" class="compare-pick-input" id="cmpPick3" placeholder="Add a third…" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="cmpResults3" aria-autocomplete="list" aria-label="Search player 3">
                <button type="button" class="compare-pick-clear" id="cmpClear3" aria-label="Clear player 3" hidden>&times;</button>
                <div class="compare-pick-results" id="cmpResults3" role="listbox"></div>
              </div>
              <div class="compare-tier-suggest" id="cmpSuggest3" hidden></div>
            </div>
          </div>
          <div class="compare-actions" id="cmpActions" hidden>
            <button type="button" class="compare-action-btn compare-add-third" id="cmpAddThird" data-cmp-action="addthird" title="Add a third player to the comparison">&#43; Add third</button>
            <button type="button" class="compare-action-btn" data-cmp-action="swap" title="Swap the two players">&#8646; Swap sides</button>
            <button type="button" class="compare-action-btn" data-cmp-action="copy" title="Copy a shareable link">Copy link</button>
            <button type="button" class="compare-action-btn" data-cmp-action="watch" title="Add both players to your watchlist">&#9734; Watch both</button>
            <a class="compare-action-btn" id="cmpTradeLink" href="/trade" title="Load these two into the trade calculator">Trade calculator &#8599;</a>
          </div>
          <div class="compare-empty" id="cmpEmptyState">
            <div class="compare-features">
              <div class="compare-feature"><span class="cf-ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 17 9 11 13 15 21 6"></polyline><polyline points="15 6 21 6 21 12"></polyline></svg></span><span>Dynasty value</span></div>
              <div class="compare-feature"><span class="cf-ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="6" y1="20" x2="6" y2="11"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="18" y1="20" x2="18" y2="14"></line></svg></span><span>Advanced metrics</span></div>
              <div class="compare-feature"><span class="cf-ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="17" rx="2"></rect><line x1="3" y1="9" x2="21" y2="9"></line><line x1="8" y1="2" x2="8" y2="6"></line><line x1="16" y1="2" x2="16" y2="6"></line></svg></span><span>Weekly usage</span></div>
            </div>
            <div class="compare-empty-block" id="cmpRecent" hidden>
              <div class="compare-empty-title">Recently compared</div>
              <div class="compare-chip-row" id="cmpRecentChips"></div>
            </div>
            <div class="compare-empty-block">
              <div class="compare-empty-title">Popular matchups</div>
              <div class="compare-chip-row" id="cmpPopularChips">{popular_html}</div>
            </div>
          </div>
          <div id="comparePageResult" class="compare-page-result"></div>
          {connect_cta}
          <section class="static-section" data-tier3="compare-editorial" style="max-width:860px;margin:24px auto 0;">
            <h2 class="static-section-title">How to read a head to head comparison</h2>
            <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
              A comparison answers three different questions, and confusing them is how
              managers pick the wrong player. Value asks what each player costs: the
              market price on the shared dynasty scale, the number a trade has to
              respect. Production asks what each player is doing now: recent scoring,
              snap share, target share and the other opportunity signals that show
              whether the points rest on a real role. Age asks how long it lasts: a
              twenty four year old and a twenty nine year old with identical value and
              production are different assets, because one carries years of prime
              seasons the other has already spent. Read all three before you decide.
              The player who wins on value alone may simply be the more expensive
              version of the same weekly output.
            </p>
            <p style="color:var(--text-muted);font-size:15px;line-height:1.75;">
              The lower value player is sometimes the right pick. A contender one
              starter short should take the older producer whose points arrive this
              season over the younger asset whose value is stored in future years. A
              team thin at a scarce position should pay the premium the chart shows
              rather than pretend a cheaper flex piece replaces it. And when the values
              sit close, trust the role: the player whose opportunity is growing beats
              the player whose efficiency is carrying him. Once a pair is close here,
              load both names into the <a href="/trade">trade calculator</a> to see
              what a fair deal between them actually requires.
            </p>
          </section>
        </div>
      </main>
    </div>
    """


@seo_pages_bp.route("/compare")
@seo_pages_bp.route("/<platform>/<int:season>/<league_id>/compare")
def page_compare(platform: str | None = None, season: int | None = None,
                 league_id: str | None = None):
    # Waiver "Compare to roster" used ?a= (the trade-calc share param). Accept
    # it as an alias so those links land on the same deep-link as ?p1=.
    p1 = request.args.get("p1") or request.args.get("a")
    p2 = request.args.get("p2") or request.args.get("b")
    n1 = _compare_name_for_id(p1)
    n2 = _compare_name_for_id(p2)
    if n1 and n2:
        title = f"{n1} vs {n2} Dynasty Comparison | BR Fantasy"
        desc = (f"Compare {n1} and {n2}: dynasty fantasy football trade value, advanced "
                f"metrics, and weekly usage side by side.")
    else:
        title = "Compare Players | BR Fantasy"
        desc = ("Put any two dynasty fantasy football players side by side: trade value, "
                "advanced metrics, and weekly usage.")
    body = build_compare_page_body(
        _compare_popular_matchups(),
        # The connect CTA is for logged-out visitors only. Google-linked
        # managers carry account_id with no Sleeper identity, so gating on the
        # Sleeper username alone wrongly showed it to them.
        show_connect_cta=not (session.get("account_id") or session.get("viewer_username")),
    )
    if league_id and platform and season:
        return render_page(
            title, league_id, "compare", body, platform, season,
            description=desc, lite_js=True,
        )
    # Do not pass a remembered league_id into render_page -- that would flip this
    # public SEO page to noindex. Nav still inherits session last_* for signed-in
    # chrome via render_page's own session fallback.
    nav_platform = session.get("last_platform")
    try:
        nav_season = int(session.get("last_season")) if session.get("last_season") else None
    except (TypeError, ValueError):
        nav_season = None
    return render_page(
        title, None, "compare", body, nav_platform, nav_season,
        description=desc, noindex=False, lite_js=True,
    )


# ── Rankings Hub ──────────────────────────────────────────────────────────────

def _rankings_cta_href() -> str | None:
    """Google sign-in href for the rankings board conversion block.

    Signed-out visitors only (same session signal the compare page uses
    for its connect banner): the existing /auth/google flow with ``next``
    set to this exact page, query string included, so sign-in returns
    here and the league linking chrome takes it from there. Signed-in
    readers (account or Sleeper viewer) get None and never see the block.
    """
    if session.get("account_id") or session.get("viewer_username"):
        return None
    from urllib.parse import quote as _url_quote
    nxt = request.path + (
        ("?" + request.query_string.decode()) if request.query_string else ""
    )
    return "/auth/google?intent=login&next=" + _url_quote(nxt, safe="")


def _rankings_page(position: str | None = None):
    from dashboard_services.pages.dynasty_pages import build_rankings_hub_body
    # Use the shared 15-min cache (it already loads from the DB and applies the
    # same FC-zeroing / rookie processing other pages use). Calling
    # load_current_values_from_db() directly here bypassed the cache on all five
    # ranking routes and could show raw, inconsistent values.
    try:
        value_table = get_model_value_table_cached() or []
    except Exception:
        value_table = []

    if not value_table:
        label = f" {position}" if position else ""
        body = (
            "<div class='static-page'><div class='static-card-page'>"
            f"<h1>Dynasty{label} rankings temporarily unavailable</h1>"
            "<p>The current value table could not be loaded. Please try again shortly. "
            "You can still read the <a href='/guides'>strategy guides</a>.</p>"
            "</div></div>"
        )
        return render_page(
            f"Dynasty{label} Rankings | BR Fantasy", None, "players", body,
            noindex=True, ad_eligible=False, lite_js=True,
        ), 503, {"Retry-After": "300"}

    from datetime import datetime as _dt
    as_of  = _dt.now().strftime("%B %d, %Y")
    year   = _dt.now().year
    fmt = (request.args.get("format") or "1qb").strip().lower()
    if fmt not in ("sf", "1qb"):
        fmt = "1qb"
    show_all = (request.args.get("show") or "").strip().lower() == "all"
    # No role job labels on the dynasty hub: dynasty value is a
    # multi-year asset price, so a current-season job label would
    # mislead here. Labels live on /players, the ROS hub and Start/Sit.
    body   = build_rankings_hub_body(value_table, position=position, as_of_date=as_of, format=fmt, show_all=show_all, cta_signin_href=_rankings_cta_href())
    pos_lbl = f" {position}" if position else ""
    return render_page(
        f"Dynasty{pos_lbl} Rankings {year} | BR Fantasy",
        None, "players", body,
        description=(
            f"Dynasty fantasy football{pos_lbl.lower()} rankings updated {as_of}. "
            f"Real trade values for 1QB and Superflex leagues."
        ),
        lite_js=True,
    )


@seo_pages_bp.route("/rankings")
def rankings_index():
    # Bare /rankings has no page of its own; the dynasty board is the
    # canonical rankings landing (same 301 pattern as the slug
    # canonicalization below).
    return redirect("/rankings/dynasty", code=301)


@seo_pages_bp.route("/rankings/dynasty")
def rankings_dynasty():
    return _rankings_page(None)

@seo_pages_bp.route("/rankings/dynasty-qb")
def rankings_dynasty_qb():
    return _rankings_page("QB")

@seo_pages_bp.route("/rankings/dynasty-rb")
def rankings_dynasty_rb():
    return _rankings_page("RB")

@seo_pages_bp.route("/rankings/dynasty-wr")
def rankings_dynasty_wr():
    return _rankings_page("WR")

@seo_pages_bp.route("/rankings/dynasty-te")
def rankings_dynasty_te():
    return _rankings_page("TE")


# ── Rest-of-season rankings (public snapshots of the /players ROS mode) ─────

def _ros_rankings_page(position: str | None = None):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body
    from utils.ros_rankings import load_ros_map

    try:
        value_table = get_model_value_table_cached() or []
    except Exception:
        value_table = []
    try:
        season = int((get_nfl_state() or {}).get("season") or datetime.now().year)
    except Exception:
        season = datetime.now().year
    ros_payload = load_ros_map(season)

    if not ros_payload.get("players"):
        label = f" {position}" if position else ""
        body = (
            "<div class='static-page'><div class='static-card-page'>"
            f"<h1>ROS{label} rankings temporarily unavailable</h1>"
            "<p>The remaining schedule and projections for this week are not "
            "published yet. Please try again shortly. You can still read the "
            "<a href='/guides'>strategy guides</a>.</p>"
            "</div></div>"
        )
        return render_page(
            f"ROS{label} Rankings | BR Fantasy", None, "players", body,
            noindex=True, ad_eligible=False, lite_js=True,
        ), 503, {"Retry-After": "300"}

    year = datetime.now().year
    updated = ros_payload.get("updated") or datetime.now().strftime("%B %d, %Y")
    # Defenses and kickers carry no model value, so they never appear
    # in the value table the body reads names from: fill their identity
    # (name / team / position) from the ROS identity index (kickers
    # normalized from the stored "PK", defenses synthesized from the
    # teams index), or their rows would render as Unknown. Only pids
    # the ROS payload actually carries and the table lacks are
    # appended; fail-soft like the role labels below.
    try:
        _known_ids = {str(r.get("id")) for r in value_table
                      if isinstance(r, dict) and r.get("id") is not None}
        _missing = [pid for pid in (ros_payload.get("players") or {})
                    if str(pid) not in _known_ids]
        if _missing:
            from utils.ros_rankings import ros_identity_index
            _index = ros_identity_index()
            value_table = list(value_table) + [
                {"id": str(pid),
                 "name": (_index.get(str(pid)) or {}).get("name") or str(pid),
                 "team": (_index.get(str(pid)) or {}).get("team") or "",
                 "position": str((_index.get(str(pid)) or {}).get("pos")
                                 or (_index.get(str(pid)) or {}).get("position")
                                 or "").upper()}
                for pid in _missing if isinstance(_index.get(str(pid)), dict)
            ]
    except Exception:
        pass
    # Role job labels for row decoration; fail-soft like the dynasty hub.
    try:
        from dashboard_services.player_roles import get_role_labels
        role_labels = get_role_labels(season)
    except Exception:
        role_labels = None
    # League settings (Kaedon, 2026-11-22): QB format + team size via
    # query params, validated against the shapes the replacement-level
    # ordering supports. Default is 1QB, 12-team; a non-default shape
    # renders noindex so the canonical page stays the bare URL. The
    # ordering itself is arithmetic on the cached ROS map, so a
    # settings switch never triggers the pool-wide compute.
    _fmt = (request.args.get("fmt") or "1qb").strip().lower()
    league_type = "sf" if _fmt == "sf" else "1qb"
    try:
        league_size = int(request.args.get("size") or 12)
    except (TypeError, ValueError):
        league_size = 12
    if league_size not in (8, 10, 12, 14):
        league_size = 12
    is_default_shape = league_type == "1qb" and league_size == 12
    body = build_ros_rankings_body(
        ros_payload, value_table, position=position,
        role_labels=role_labels,
        league_type=league_type, league_size=league_size,
        cta_signin_href=_rankings_cta_href())
    pos_lbl = f" {position}" if position else ""
    return render_page(
        f"ROS{pos_lbl} Rankings {year} | BR Fantasy",
        None, "players", body,
        description=(
            f"Rest of season fantasy football{pos_lbl.lower()} rankings, updated {updated}. "
            f"Projected points for every remaining week, full PPR scoring."
        ),
        lite_js=True,
        noindex=not is_default_shape,
    )


@seo_pages_bp.route("/rankings/rest-of-season")
def rankings_rest_of_season():
    return _ros_rankings_page(None)

@seo_pages_bp.route("/rankings/rest-of-season-qb")
def rankings_rest_of_season_qb():
    return _ros_rankings_page("QB")

@seo_pages_bp.route("/rankings/rest-of-season-rb")
def rankings_rest_of_season_rb():
    return _ros_rankings_page("RB")

@seo_pages_bp.route("/rankings/rest-of-season-wr")
def rankings_rest_of_season_wr():
    return _ros_rankings_page("WR")

@seo_pages_bp.route("/rankings/rest-of-season-te")
def rankings_rest_of_season_te():
    return _ros_rankings_page("TE")

@seo_pages_bp.route("/rankings/rest-of-season-def")
def rankings_rest_of_season_def():
    return _ros_rankings_page("DEF")

@seo_pages_bp.route("/rankings/rest-of-season-k")
def rankings_rest_of_season_k():
    return _ros_rankings_page("K")


# ── Player value pages + guest breakouts/prospects ───────────────────────────

@seo_pages_bp.route("/player/<slug>")
@seo_pages_bp.route("/player/<slug>/trade-value")
def page_player_trade_value(slug: str):
    from dashboard_services.pages.player_page import build_player_page_body, slugify
    from utils.utils import load_relevant_index, load_players_index

    slug_norm = slugify(slug)
    idx = get_player_slug_index()
    pid = idx.get(slug_norm)
    if not pid:
        # An unknown player is not the rankings page. Return an honest, useful
        # 404 and keep both indexing and advertising off this failure response.
        display_name = html.escape((slug or "Player").replace("-", " ").title())
        body = (
            "<div class='static-page'><div class='static-card-page'>"
            f"<h1>Player not found</h1><p>We could not find {display_name} in the current "
            "player index.</p><p><a href='/players'>Browse current player values</a> or "
            "<a href='/trade'>open the trade calculator</a>.</p></div></div>"
        )
        return render_page(
            "Player Not Found | BR Fantasy", None, "players", body,
            noindex=True, ad_eligible=False, lite_js=True,
        ), 404

    # Canonical-slug redirect: if the requested slug isn't the normalized one,
    # or it's the bare /player/<slug> form, send 301 to /player/<slug>/trade-value.
    canonical_path = f"/player/{slug_norm}/trade-value"
    if request.path != canonical_path:
        return redirect(canonical_path, code=301)

    try:
        nfl_state = get_nfl_state() or {}
        season = int(nfl_state.get("season") or datetime.now().year)

        players_index = load_relevant_index() or {}
        meta = players_index.get(pid)
        if not meta:
            meta = (load_players_index() or {}).get(pid) or {}

        table = get_model_value_table_cached() or []
        pv = next((p for p in table if str(p.get("id")) == str(pid)), {})
        if not pv:
            raise LookupError("player is absent from the current value table")

        # Single sorted ranking by 1QB value, reused for overall rank + neighbors.
        ranked_1qb = sorted(
            [x for x in table
             if x.get("position") not in ("K", "DEF", "PICK") and float(x.get("value") or 0) > 0],
            key=lambda x: float(x.get("value") or 0), reverse=True,
        )
        my_idx = next((i for i, p in enumerate(ranked_1qb) if str(p.get("id")) == str(pid)), None)
        ovr_rank = (my_idx + 1) if my_idx is not None else None

        ranked_sf = sorted(
            [x for x in table
             if x.get("position") not in ("K", "DEF", "PICK") and float(x.get("sf_value") or 0) > 0],
            key=lambda x: float(x.get("sf_value") or 0), reverse=True,
        )
        sf_ovr_rank = next((i + 1 for i, p in enumerate(ranked_sf) if str(p.get("id")) == str(pid)), None)

        # Players with the nearest 1QB value (internal links / discovery)
        from dashboard_services.pages.player_page import slugify as _slugify
        similar_players = []
        if my_idx is not None:
            lo = max(0, my_idx - 3)
            neighbors = ranked_1qb[lo:my_idx] + ranked_1qb[my_idx + 1:my_idx + 4]
            for sp in neighbors:
                sp_name = sp.get("name") or ""
                sp_slug = _slugify(sp_name)
                if sp_slug:
                    similar_players.append({
                        "name": sp_name,
                        "slug": sp_slug,
                        "value": sp.get("value"),
                        "pos_rank_label": sp.get("pos_rank_label"),
                    })

        try:
            history = get_player_value_history(pid, days=365, league_type="1qb", league_size=10)
        except Exception:
            history = []

        name = meta.get("name") or pv.get("name") or "Player"
        pos = str(meta.get("pos") or pv.get("position") or "").upper()
        team = meta.get("team")
        age = age_from_bday(meta.get("bDay")) or pv.get("age") or meta.get("age")

        ppg = _public_player_ppg(pid, season)
        body = build_player_page_body(
            player_id=pid, name=name, position=pos, team=team, age=age,
            # The hero renders at 160 CSS px (.player-modal-headshot), so
            # serve the ESPN combiner crop at 2x (320) instead of the raw
            # 600px full PNG (~258 KB -> ~84 KB, same cquality=100). The
            # og:image below keeps the raw full-size URL on purpose.
            headshot=_hires_headshot_url(_espn_headshot_from_meta(meta), 320) or None,
            value_1qb=pv.get("value"), sf_value=pv.get("sf_value"),
            pos_rank_label=pv.get("pos_rank_label"), ovr_rank=ovr_rank,
            sf_pos_rank_label=pv.get("sf_pos_rank_label"), sf_ovr_rank=sf_ovr_rank,
            ppg=ppg, value_history=history, season=season,
            similar_players=similar_players,
        )

        _val = pv.get("value")
        _pos_phrase = f"{pos} " if pos else ""
        title = f"{name} Dynasty Trade Value {season} - {_pos_phrase}Rankings | BR Fantasy"
        desc_val = f" Current value: {int(_val)}." if _val else ""
        description = (
            f"{name} {season} fantasy football trade value for dynasty and redraft leagues."
            f"{desc_val} See {name}'s value history chart, positional rank, and recent real "
            f"trades, then run the deal through the trade calculator."
        )
        _img = _espn_headshot_from_meta(meta)
        from app import _site_origin as _origin_fn
        _origin = _origin_fn()
        _page_url = f"{_origin}/player/{slug_norm}" if _origin else f"/player/{slug_norm}"
        _card = "summary_large_image" if _img else "summary"
        og_tags = (
            f"<meta property='og:site_name' content='BR Fantasy'>"
            f"<meta property='og:title' content='{html.escape(title)}'>"
            f"<meta property='og:description' content='{html.escape(description)}'>"
            f"<meta property='og:type' content='profile'>"
            f"<meta property='og:url' content='{html.escape(_page_url)}'>"
            + (f"<meta property='og:image' content='{html.escape(_img)}'>" if _img else "")
            + f"<meta name='twitter:card' content='{_card}'>"
            f"<meta name='twitter:title' content='{html.escape(title)}'>"
            f"<meta name='twitter:description' content='{html.escape(description)}'>"
            + (f"<meta name='twitter:image' content='{html.escape(_img)}'>" if _img else "")
        )

        # AdSense Tier 2 kept these pages noindex and out of the sitemap
        # as templated per-player output. Reversed 2026-12-25 (owner's
        # call): the pages carry substantive per-player content (both
        # formats' values, trend prose, FAQ, similar-player links), the
        # value chart and rankings boards link to them, and the sitemap
        # now submits them, so the served page is indexable. The 404 and
        # 503 paths above keep their noindex.
        return render_page(title, None, "players", body,
                           description=description, og_tags=og_tags,
                           lite_js=True)
    except Exception:
        logger.exception("[player-page] render failed for slug=%s pid=%s", slug, pid)
        # This is an unavailable response, not indexable player content. A 503
        # asks crawlers to retry without turning a transient provider failure
        # into a misleading soft-200 page.
        _fb_name = html.escape((slug or 'Player').replace('-', ' ').title())
        return render_page(
            f"{_fb_name} Trade Value | BR Fantasy", None, "players",
            f"<div class='static-page'><div class='static-card-page'>"
            f"<h1>{_fb_name}</h1><p>Trade value details are temporarily unavailable. "
            f"<a href='/players'>Browse all player values</a> or "
            f"<a href='/trade'>open the trade calculator</a>.</p></div></div>",
            description=f"{_fb_name} dynasty and redraft trade value.",
            noindex=True, ad_eligible=False, lite_js=True,
        ), 503, {"Retry-After": "300"}



@seo_pages_bp.route("/breakouts")
def page_breakouts_guest():
    nfl_state = get_nfl_state() or {}
    current_season = int(nfl_state.get("season") or datetime.now().year)
    return page_breakouts(platform="sleeper", season=current_season, league_id=None)


@seo_pages_bp.route("/prospects")
def page_prospects_guest():
    nfl_state = get_nfl_state() or {}
    current_season = int(nfl_state.get("season") or datetime.now().year)
    return page_prospects(platform="sleeper", season=current_season, league_id=None)
