"""My Season Wrapped: the cross-league (portfolio) Wrapped deck.

Aggregates a signed-in user's season across ALL their connected leagues
(Sleeper, ESPN, Yahoo, Fleaflicker) into one story deck, built on the
existing Wrapped slide system in dashboard_services.pages.history_page.
No platform can do this inside its own app; the aggregation is the point.

Data integrity rules (standing): every figure is computed from the user's
real per-league data at runtime. A slide whose data does not exist for
that user is OMITTED, never filled with a plausible default. Cross-league
comparisons are normalized by record / win rate / standing, never raw
points across different scoring systems (points appear only inside one
league's own context: the spotlight slide).

The aggregation half of this module is pure (plain dicts in, plain dicts
out) so it is unit-testable without Flask, pandas, or a database. The
loader half adapts the site's existing per-league services (portfolio
record/rank, the playoff + championship sim caches, the draft recap
payload, account league membership) into the aggregation's input shape.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_PLATFORM_LABELS = {
    "sleeper": "Sleeper",
    "espn": "ESPN",
    "yahoo": "Yahoo",
    "fleaflicker": "Fleaflicker",
}


def platform_label(platform) -> str:
    p = str(platform or "").strip().lower()
    return _PLATFORM_LABELS.get(p, p.title() if p else "League")


def _f(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _i(value, default=None):
    v = _f(value, None)
    return int(v) if v is not None else default


def _record_str(wins, losses, ties=0) -> str:
    base = f"{int(wins)}-{int(losses)}"
    return f"{base}-{int(ties)}" if ties else base


def _win_pct(wins, losses, ties=0) -> float | None:
    games = (wins or 0) + (losses or 0) + (ties or 0)
    if games <= 0:
        return None
    return ((wins or 0) + 0.5 * (ties or 0)) / games


# ── Aggregation (pure) ──────────────────────────────────────────────────────

def aggregate_portfolio(leagues: list[dict]) -> dict:
    """Combine per-league viewer rows into the My Season aggregate.

    Each input league dict (all fields optional except identity):
        platform, league_id, season, name, team_name,
        wins, losses, ties, pf, rank, total_teams, playoff_spots,
        playoff_odds, title_odds, loaded (bool), fail_note (str),
        roster_players: [{name, pos}],
        draft_picks: [{name, pos, delta_pick, round, label,
                       draft_pos_rank, finish_label}]  (viewer's picks only)

    Leagues with ``loaded`` falsy never contribute figures; they are
    collected into ``failed`` for the single verdict footnote.
    """
    ready = [lg for lg in (leagues or []) if lg.get("loaded")]
    failed = [lg for lg in (leagues or []) if not lg.get("loaded")]

    wins = sum(_i(lg.get("wins"), 0) for lg in ready)
    losses = sum(_i(lg.get("losses"), 0) for lg in ready)
    ties = sum(_i(lg.get("ties"), 0) for lg in ready)
    games = wins + losses + ties

    # Playoff position: determinable only where the league's playoff
    # cutoff and the viewer's standing are both known.
    pos_known = [lg for lg in ready
                 if _i(lg.get("rank")) is not None
                 and _i(lg.get("playoff_spots"))]
    pos_in = [lg for lg in pos_known
              if _i(lg.get("rank")) <= _i(lg.get("playoff_spots"))]

    with_title = [lg for lg in ready if _f(lg.get("title_odds")) is not None]
    title_sorted = sorted(with_title,
                          key=lambda lg: -_f(lg.get("title_odds")))
    title_favorite = title_sorted[0] if title_sorted else None
    avg_title = (sum(_f(lg.get("title_odds")) for lg in with_title)
                 / len(with_title)) if with_title else None

    def _rated(lg):
        return _win_pct(_i(lg.get("wins"), 0), _i(lg.get("losses"), 0),
                        _i(lg.get("ties"), 0))

    with_record = [lg for lg in ready if _rated(lg) is not None]
    best_sorted = sorted(
        with_record,
        key=lambda lg: (-_rated(lg), -_i(lg.get("wins"), 0),
                        str(lg.get("name") or "")))
    worst = best_sorted[-1] if len(best_sorted) >= 2 else (
        best_sorted[0] if best_sorted else None)

    # Draft value: only the viewer's own graded picks, across leagues.
    picks = []
    for lg in ready:
        for pk in (lg.get("draft_picks") or []):
            if _f(pk.get("delta_pick")) is None:
                continue
            picks.append({**pk, "_league": lg})
    steal = max(picks, key=lambda pk: _f(pk.get("delta_pick")),
                default=None)
    if steal is not None and _f(steal.get("delta_pick")) <= 0:
        steal = None
    bust = min(picks, key=lambda pk: _f(pk.get("delta_pick")),
               default=None)
    if bust is not None and _f(bust.get("delta_pick")) >= 0:
        bust = None

    # Most drafted: current-roster ownership counts across leagues.
    total_leagues_with_rosters = 0
    counts: dict[str, dict] = {}
    for lg in ready:
        players = lg.get("roster_players") or []
        if not players:
            continue
        total_leagues_with_rosters += 1
        seen = set()
        for pl in players:
            name = str(pl.get("name") or "").strip()
            if not name:
                continue
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            entry = counts.setdefault(key, {
                "name": name, "pos": str(pl.get("pos") or "").upper(),
                "leagues": [],
            })
            if not entry["pos"]:
                entry["pos"] = str(pl.get("pos") or "").upper()
            entry["leagues"].append(str(lg.get("name") or "League"))
    most_drafted = sorted(
        counts.values(),
        key=lambda e: (-len(e["leagues"]), e["name"].lower()))
    most_drafted = [e for e in most_drafted if len(e["leagues"]) >= 2]

    # Postseason recount (fail-closed): a league contributes only the
    # finishes its real winners bracket positively confirms for the
    # viewer's team (``postseason`` per league, from
    # utils.standings.postseason_finish via the loader). The playoffs
    # row additionally counts leagues whose playoff position is
    # positively known from the standings (rank inside the cutoff):
    # that is known data, not a bracket claim. Semifinals and beyond
    # come from brackets only. No confirmed bracket anywhere -> the
    # whole block is None and the slide is omitted, never zero-filled.
    post_confirmed = [lg for lg in ready
                       if isinstance(lg.get("postseason"), dict)
                       and lg["postseason"].get("confirmed")]
    postseason = None
    if post_confirmed:
        in_field = 0
        for lg in ready:
            fin = lg.get("postseason")
            if isinstance(fin, dict) and fin.get("confirmed"):
                in_field += 1
            elif (_i(lg.get("rank")) is not None
                    and _i(lg.get("playoff_spots"))
                    and _i(lg.get("rank")) <= _i(lg.get("playoff_spots"))):
                in_field += 1
        postseason = {
            "playoffs": in_field,
            "playoffs_of": len(ready) + len(failed),
            "semifinals": sum(1 for lg in post_confirmed
                              if lg["postseason"].get("semifinalist")),
            "championships": sum(1 for lg in post_confirmed
                                 if lg["postseason"].get("finalist")),
            "titles": sum(1 for lg in post_confirmed
                          if lg["postseason"].get("champion")),
            "confirmed_leagues": len(post_confirmed),
        }

    return {
        "leagues": ready,
        "failed": failed,
        "n_leagues": len(ready),
        "n_total": len(ready) + len(failed),
        "wins": wins, "losses": losses, "ties": ties, "games": games,
        "record": _record_str(wins, losses, ties) if games else "",
        "win_pct": _win_pct(wins, losses, ties),
        "playoff_in": len(pos_in),
        "playoff_known": len(pos_known),
        "postseason": postseason,
        "title_favorite": title_favorite,
        "title_ladder": title_sorted,
        "avg_title_odds": avg_title,
        "best_teams": best_sorted,
        "worst": worst,
        "steal": steal,
        "bust": bust,
        "most_drafted": most_drafted[:3],
        "most_drafted_total": total_leagues_with_rosters,
    }


def my_season_available(agg: dict) -> bool:
    """Gate: the deck exists only for users with 2+ loaded leagues."""
    return bool(agg) and int(agg.get("n_leagues") or 0) >= 2


# ── Global availability gate: hidden until the end of NFL Week 17 ──────────
# Kaedon (2026-12-11): a season retrospective must not show while the
# season is still being played. ONE global gate, no per-league math: the
# deck (Portfolio launcher and /api/my-season/wrapped) stays hidden until
# NFL Week 17 has ended; from then on every league counts into it.
MY_SEASON_UNLOCK_WEEK = 17


def completed_nfl_week(nfl_state) -> int:
    """Last fully completed NFL week per Sleeper's NFL state.

    Mirrors utils.push_notifications._recap_completed_week, the
    derivation the recap surfaces use: Sleeper flips ``week`` to the
    upcoming week when a week ends and reports the finished one as
    ``previous_week``; trust that when usable, else ``week - 1``.
    Returns 0 when no week has completed (or the state is unusable)."""
    state = nfl_state or {}
    week = _i(state.get("week"), 0) or 0
    prev = _i(state.get("previous_week"), 0) or 0
    if 1 <= prev < week:
        return prev
    return week - 1 if week > 1 else 0


def my_season_unlocked(season, nfl_state) -> bool:
    """True when My Season Wrapped may be shown for ``season``.

    The signal is the site's source of truth for the NFL week,
    ``get_nfl_state()`` (Sleeper's NFL state). A Wrapped for a past
    season (older than the state's season) is always unlocked and one
    for a future season never is. For the current season, Week 17 is
    over once the completed week reaches 17, which the state reports
    when it advances to Week 18 (previous_week 17) or into the
    postseason. An unknown or empty state reads CLOSED: never show a
    Wrapped early on a guess."""
    state = nfl_state or {}
    state_season = _i(state.get("season"))
    want = _i(season)
    if want and state_season:
        if want < state_season:
            return True
        if want > state_season:
            return False
    if not state:
        return False
    if str(state.get("season_type") or "").lower() == "post":
        return True
    return completed_nfl_week(state) >= MY_SEASON_UNLOCK_WEEK


# ── Slide building (pure dicts for the shared Wrapped renderer) ─────────────

def _slide(kind, eyebrow, theme, **kw):
    s = {"kind": kind, "eyebrow": eyebrow, "num": False, "big": "",
         "dp": 0, "suffix": "", "label": "", "sub": "", "theme": theme}
    s.update(kw)
    return s


def _pct_txt(v) -> str:
    return f"{_f(v):.1f}%"


def build_my_season_slides(agg: dict, season, display_name: str) -> list:
    """The My Season deck, mirroring the approved mock's structure.
    Slides whose data is missing for this user are omitted."""
    if not my_season_available(agg):
        return []
    ready = agg["leagues"]
    season_txt = str(season or "")
    slides = []

    # 1. Cover
    platforms = []
    for lg in ready:
        lbl = platform_label(lg.get("platform"))
        if lbl not in platforms:
            platforms.append(lbl)
    boxes = [{"text": str(agg["n_total"]), "label": "Leagues"}]
    if agg["record"]:
        boxes.append({"text": agg["record"], "label": "Combined record"})
    if agg["playoff_known"]:
        boxes.append({"text": f"{agg['playoff_in']} of {agg['playoff_known']}",
                      "label": "In playoff position"})
    if agg["games"]:
        # Fourth cover box: the combined win rate the aggregate
        # already computes for the Combined Record slide.
        boxes.append({"text": f"{agg['win_pct'] * 100:.1f}%",
                      "label": "Win rate"})
    slides.append(_slide(
        "cover", "PORTFOLIO WRAPPED · ALL YOUR LEAGUES", "navy",
        big=str(display_name or "Your season"),
        word1="MY", word2="SEASON", boxes=boxes,
        sub=f"{agg['n_total']} leagues · {' · '.join(platforms)}"))

    # 2. Playoff position
    if agg["playoff_known"]:
        slides.append(_slide(
            "msplayoff", "PLAYOFF POSITION", "pink", num=True,
            big=str(agg["playoff_in"]), suffix=f" of {agg['playoff_known']}",
            label="leagues in playoff position",
            sub="In the field today, with the bracket set by each "
                "league's own cutoff."))

    # 3. Combined record
    if agg["games"]:
        slides.append(_slide(
            "msrecord", "COMBINED RECORD", "cream", num=True,
            big=agg["record"],
            label=f"{agg['win_pct'] * 100:.1f}% win rate",
            sub=f"Every league you run, one record: {agg['wins']} wins "
                f"against {agg['losses']} losses"
                + (f" and {agg['ties']} ties." if agg["ties"] else ".")))

    fav = agg["title_favorite"]
    # 4. Title favorite
    if fav is not None:
        slides.append(_slide(
            "mstitle", "TITLE FAVORITE", "royal", num=True,
            big=f"{_f(fav.get('title_odds')):.1f}", suffix="%",
            label=str(fav.get("name") or "League"),
            sub=f"Your best shot at a title. "
                f"{fav.get('team_name') or 'Your team'} sits "
                f"{_record_str(_i(fav.get('wins'), 0), _i(fav.get('losses'), 0), _i(fav.get('ties'), 0))}"
                + (f", {_ordinal(_i(fav.get('rank')))} of {_i(fav.get('total_teams'))}."
                   if _i(fav.get("rank")) and _i(fav.get("total_teams")) else ".")))

    # 5. Biggest steal (viewer's own picks only)
    steal = agg["steal"]
    if steal is not None:
        lg = steal["_league"]
        meta = " · ".join(x for x in [
            str(steal.get("pos") or ""),
            str(lg.get("name") or ""),
        ] if x)
        case = (f"Drafted {steal.get('label') or ''}"
                + (f" as the {steal.get('pos')}{steal.get('draft_pos_rank')}"
                   if steal.get("draft_pos_rank") else "")
                + (f", finished {steal.get('finish_label')}"
                   if steal.get("finish_label") else "")
                + f" in {lg.get('name') or 'that league'}.").replace("  ", " ")
        slides.append(_slide(
            "mvp", "BIGGEST STEAL", "lime", num=True,
            big=f"{_f(steal.get('delta_pick')):+.0f}",
            title="Biggest steal",
            hero={"name": str(steal.get("name") or ""), "meta": meta,
                  "case": case},
            bgword="STEAL"))

    # 6. Best teams (plain text rows, no pills, no panel)
    if len(agg["best_teams"]) >= 2:
        rows = []
        for i, lg in enumerate(agg["best_teams"][:5]):
            rows.append({
                "seed": i + 1,
                "n": str(lg.get("name") or "League"),
                "v": _record_str(_i(lg.get("wins"), 0), _i(lg.get("losses"), 0),
                                 _i(lg.get("ties"), 0)),
                "pf": (f"{_ordinal(_i(lg.get('rank')))} of {_i(lg.get('total_teams'))}"
                       if _i(lg.get("rank")) and _i(lg.get("total_teams")) else ""),
                "cls": "",
            })
        slides.append(_slide(
            "standings", "BEST TEAMS", "black", title="Your best teams",
            head="Best Teams", rows=rows,
            sub="Ranked by win rate across your leagues."))

    # 7. Spotlight: highest title odds wins; when no league carries title
    # odds, the best win rate is the spotlight (one rule, stated here).
    spot = fav if fav is not None else (agg["best_teams"][0]
                                        if agg["best_teams"] else None)
    if spot is not None:
        ys = {}
        if _i(spot.get("rank")):
            ys["finish"] = _i(spot.get("rank"))
        if _i(spot.get("wins")) is not None:
            ys["record"] = _record_str(_i(spot.get("wins"), 0),
                                       _i(spot.get("losses"), 0),
                                       _i(spot.get("ties"), 0))
        if _f(spot.get("pf")):
            ys["pf"] = _f(spot.get("pf"))
        sub_bits = [str(spot.get("team_name") or "")]
        if _f(spot.get("title_odds")) is not None:
            sub_bits.append(f"{_pct_txt(spot.get('title_odds'))} title odds")
        if spot.get("next_matchup"):
            sub_bits.append(f"Next: {spot['next_matchup']}")
        slides.append(_slide(
            "yourseason", "SPOTLIGHT", "orange",
            title=str(spot.get("name") or "League"), ys=ys,
            sub=" · ".join(x for x in sub_bits if x)))

    # 8. Most drafted (real cross-league roster counts)
    if agg["most_drafted"] and agg["most_drafted_total"] >= 2:
        total = agg["most_drafted_total"]
        rows = []
        for i, e in enumerate(agg["most_drafted"]):
            leagues_txt = ", ".join(e["leagues"])
            k = " · ".join(x for x in [e["pos"], leagues_txt] if x)
            rows.append((k, e["name"], f"{len(e['leagues'])}/{total}",
                         "", False))
        slides.append(_slide(
            "performers", "YOUR MOST DRAFTED", "navy",
            title="Your guys, everywhere", rows=rows, head="Most Drafted",
            sub="On your roster in the most leagues at once.",
            bgword="YOURS"))

    # 9. Title odds ladder (editorial rows on the ground, no panel)
    if len(agg["title_ladder"]) >= 2:
        rows = []
        for i, lg in enumerate(agg["title_ladder"]):
            rows.append({
                "seed": i + 1,
                "n": str(lg.get("name") or "League"),
                "v": _pct_txt(lg.get("title_odds")),
                "pf": "",
                "cls": "",
            })
        slides.append(_slide(
            "standings", "TITLE ODDS LADDER", "pink",
            title="Who can win it", head="Title Odds", rows=rows))

    # 10. Biggest bust (viewer's own picks only)
    bust = agg["bust"]
    if bust is not None:
        lg = bust["_league"]
        meta = " · ".join(x for x in [
            str(bust.get("pos") or ""),
            str(lg.get("name") or ""),
        ] if x)
        case = (f"Drafted {bust.get('label') or ''}"
                + (f" as the {bust.get('pos')}{bust.get('draft_pos_rank')}"
                   if bust.get("draft_pos_rank") else "")
                + (f", finished {bust.get('finish_label')}"
                   if bust.get("finish_label") else "")
                + f" in {lg.get('name') or 'that league'}.").replace("  ", " ")
        slides.append(_slide(
            "mvp", "BIGGEST BUST", "royal", num=True,
            big=f"{_f(bust.get('delta_pick')):+.0f}",
            title="Biggest bust",
            hero={"name": str(bust.get("name") or ""), "meta": meta,
                  "case": case},
            bgword="BUST"))

    # 11. League by league rundown (same editorial row system)
    if len(ready) >= 2:
        rows = []
        for lg in ready:
            rows.append({
                "seed": _i(lg.get("rank")) or "",
                "n": str(lg.get("name") or "League"),
                "v": _record_str(_i(lg.get("wins"), 0), _i(lg.get("losses"), 0),
                                 _i(lg.get("ties"), 0)),
                "pf": (f"{_f(lg.get('pf')):,.0f} PF"
                       if _f(lg.get("pf")) else ""),
                "cls": "",
            })
        slides.append(_slide(
            "standings", "LEAGUE BY LEAGUE", "lime",
            title="The full rundown", head="Rundown", rows=rows))

    # 12. One to forget
    worst = agg["worst"]
    if worst is not None and len(agg["best_teams"]) >= 2:
        slides.append(_slide(
            "msforget", "ONE TO FORGET", "black",
            big=str(worst.get("name") or "League"),
            sub=f"{_record_str(_i(worst.get('wins'), 0), _i(worst.get('losses'), 0), _i(worst.get('ties'), 0))}"
                + (f" · {_ordinal(_i(worst.get('rank')))} of {_i(worst.get('total_teams'))}"
                   if _i(worst.get("rank")) and _i(worst.get("total_teams")) else "")
                + (f" · {_pct_txt(worst.get('playoff_odds'))} playoff odds"
                   if _f(worst.get("playoff_odds")) is not None else "")
                + ". Every portfolio has one."))

    # 13. Championship card preview (gold; preview until a real title is won)
    if fav is not None:
        slides.append(_slide(
            "mschamp", "CHAMPIONSHIP CARD · PREVIEW", "gold",
            big="Champion",
            sub=f"If it holds, this is {fav.get('name') or 'your best league'}: "
                f"{fav.get('team_name') or 'your team'} at "
                f"{_pct_txt(fav.get('title_odds'))} title odds.",
            boxes=[{"text": "TBD", "label": "Final score"},
                   {"text": "TBD", "label": "Runner up"}]))

    # 14. Postseason recount (fail-closed): only when at least one
    # league's real bracket positively confirmed a finish for the
    # viewer's team. Counts ride as count-up rows; leagues whose
    # brackets could not confirm anything appear only in the
    # denominator of the playoffs row.
    post = agg.get("postseason")
    if post:
        slides.append(_slide(
            "mspostseason", "POSTSEASON RECAP", "navy",
            title="The postseason",
            post_rows=[
                {"label": "Made the playoffs", "num": post["playoffs"],
                 "suffix": f"of {post['playoffs_of']}"},
                {"label": "Made the semifinals",
                 "num": post["semifinals"], "suffix": ""},
                {"label": "Made the championship",
                 "num": post["championships"], "suffix": ""},
                {"label": "Won the championship",
                 "num": post["titles"], "suffix": ""},
            ],
            sub="Every finish read straight off the final bracket in "
                "each league."))

    # 15. Verdict
    if agg["avg_title_odds"] is not None or agg["games"]:
        footnote = ""
        if agg["failed"]:
            notes = []
            for lg in agg["failed"]:
                nm = str(lg.get("name") or lg.get("league_id") or "").strip()
                notes.append(
                    f"{platform_label(lg.get('platform'))} league {nm} "
                    f"could not be loaded.".replace("  ", " "))
            footnote = " ".join(notes)
        if agg["avg_title_odds"] is not None:
            slides.append(_slide(
                "msverdict", "THE VERDICT", "cream", num=True,
                big=f"{agg['avg_title_odds']:.1f}", suffix="%",
                label="average title odds across your leagues",
                sub=f"{agg['playoff_in']} of {agg['playoff_known']} leagues "
                    f"in playoff position, a {agg['record']} combined record, "
                    f"and a live title shot in "
                    f"{agg['title_favorite'].get('name') if agg['title_favorite'] else 'your best league'}.",
                footnote=footnote))
        else:
            slides.append(_slide(
                "msverdict", "THE VERDICT", "cream", num=False,
                big=agg["record"],
                label="your combined record",
                sub="Title odds have not run for your leagues yet.",
                footnote=footnote))
    return slides


def _ordinal(n):
    if not n:
        return ""
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def my_season_share_data(agg: dict, season, display_name: str) -> dict:
    """Highlights for the shared Wrapped share card (same shape the other
    decks pass to the canvas painter)."""
    highlights = []
    if agg.get("record"):
        highlights.append({"k": "COMBINED RECORD", "n": str(display_name or ""),
                           "v": agg["record"]})
    if agg.get("playoff_known"):
        highlights.append({"k": "IN PLAYOFF POSITION",
                           "n": f"{agg['playoff_in']} of {agg['playoff_known']} leagues",
                           "v": f"{agg['playoff_in']}/{agg['playoff_known']}"})
    fav = agg.get("title_favorite")
    if fav is not None:
        highlights.append({"k": "TITLE FAVORITE",
                           "n": str(fav.get("name") or ""),
                           "v": _pct_txt(fav.get("title_odds"))})
    if agg.get("avg_title_odds") is not None:
        highlights.append({"k": "AVG TITLE ODDS", "n": "Across your leagues",
                           "v": f"{agg['avg_title_odds']:.1f}%"})
    steal = agg.get("steal")
    if steal is not None:
        highlights.append({"k": "BIGGEST STEAL",
                           "n": str(steal.get("name") or ""),
                           "v": f"{_f(steal.get('delta_pick')):+.0f}"})
    return {
        "league": "My Season",
        "season": str(season or ""),
        "champion": None,
        "champion_record": "",
        "highlights": highlights[:5],
    }


# ── Loader: adapt the site's per-league services into aggregate inputs ──────

def _title_odds_for_ctx(ctx, platform, roster_id):
    """Title (championship) odds for one roster from the warm sim caches.

    Mirrors portfolio_board.odds_for_ctx: cache-only (block=False), so a
    cold sim simply yields None and the title slides omit for that league
    until a later load."""
    if not ctx or roster_id in (None, ""):
        return None
    try:
        from app import _championship_sim_cached, _playoff_sim_cached
        rows = _playoff_sim_cached(ctx, str(platform or "sleeper"),
                                   block=False) or []
        if not rows:
            return None
        champ = _championship_sim_cached(ctx, str(platform or "sleeper"),
                                         rows) or []
        for row in champ:
            if str((row or {}).get("roster_id")) == str(roster_id):
                return _f((row or {}).get("title_pct"))
    except Exception:
        logger.debug("[my-season] title odds unavailable", exc_info=True)
    return None


def _next_matchup_for(ctx, team_name):
    """The viewer's next unfinalized opponent from df_weekly, or ''."""
    try:
        df = ctx.get("df_weekly")
        if df is None or getattr(df, "empty", True) or not team_name:
            return ""
        if not {"week", "owner", "matchup_id"}.issubset(df.columns):
            return ""
        mine = df[df["owner"] == team_name]
        if "finalized" in df.columns:
            mine = mine[mine["finalized"] != True]  # noqa: E712
        if mine.empty:
            return ""
        wk = mine["week"].min()
        mid = mine[mine["week"] == wk].iloc[0]["matchup_id"]
        opp = df[(df["week"] == wk) & (df["matchup_id"] == mid)
                 & (df["owner"] != team_name)]
        if opp.empty:
            return ""
        return f"vs {opp.iloc[0]['owner']} · Week {int(wk)}"
    except Exception:
        return ""


def _postseason_finish_for(ctx, platform, league_id, season, roster_id,
                           account_id=None):
    """The viewer's confirmed winners-bracket finish in one league,
    via the same bracket source and fail-closed reader the Portfolio
    postseason cards use (platform_api.get_bracket +
    utils.standings.postseason_finish). None whenever the bracket
    cannot positively confirm the team: no bracket, an empty one, or
    the team absent from it. Never raises."""
    if not ctx or roster_id in (None, ""):
        return None
    try:
        from contextlib import nullcontext

        from dashboard_services.platform_api import get_bracket
        from utils.standings import postseason_finish
        scope = nullcontext()
        if str(platform or "").lower() == "espn" and account_id:
            from dashboard_services.providers.espn_api import (
                espn_account_scope,
            )
            scope = espn_account_scope(account_id)
        resolved = str(ctx.get("resolved_league_id")
                       or ctx.get("league_id") or league_id or "")
        with scope:
            wb = get_bracket(str(platform or "sleeper"), resolved,
                             "winners", int(season or 0)) or []
        return postseason_finish(wb, roster_id)
    except Exception:
        logger.debug("[my-season] postseason finish unavailable",
                     exc_info=True)
        return None


def collect_my_season_leagues(account_id, season, ctx_loader) -> list[dict]:
    """Load every league linked to the account into aggregate inputs.

    ``ctx_loader`` is app.get_league_ctx_from_cache. A league that cannot
    be loaded (dead connection, cold cache, unlinked team) comes back
    with loaded=False and contributes nothing but its name to the single
    verdict footnote."""
    from dashboard_services.accounts import (
        list_user_leagues,
        resolve_account_viewer_for_league,
    )

    try:
        memberships = list_user_leagues(int(account_id)) or []
    except Exception:
        logger.debug("[my-season] memberships unavailable", exc_info=True)
        return []

    # One row per league: the requested season's row when present, else
    # the newest row for that league.
    by_league: dict[tuple, dict] = {}
    for m in memberships:
        key = (str(m.get("platform") or "").lower(), str(m.get("league_id") or ""))
        if not key[1]:
            continue
        prev = by_league.get(key)
        if prev is None or int(m.get("season") or 0) > int(prev.get("season") or 0):
            by_league[key] = m
        if int(m.get("season") or 0) == int(season or 0):
            by_league[key] = m

    out = []
    for m in by_league.values():
        platform = str(m.get("platform") or "sleeper").lower()
        league_id = str(m.get("league_id") or "")
        lg_season = int(m.get("season") or season or 0)
        base = {"platform": platform, "league_id": league_id,
                "season": lg_season, "name": m.get("name") or "",
                "loaded": False}
        if m.get("connection_status") == "reauth_required":
            out.append(base)
            continue
        try:
            ctx = ctx_loader(platform, league_id, lg_season,
                             allow_build=False)
        except Exception:
            ctx = None
        if not ctx:
            out.append(base)
            continue
        try:
            rosters = ctx.get("rosters") or []
            viewer = resolve_account_viewer_for_league(
                int(account_id), platform, league_id, lg_season,
                ctx.get("users") or [], rosters)
            rid = str((viewer or {}).get("viewer_roster_id") or "")
            if not rid and m.get("team_id"):
                rid = str(m.get("team_id"))
            roster = next((r for r in rosters
                           if str(r.get("roster_id") or "") == rid), None)
            if not roster:
                out.append(base)
                continue

            from dashboard_services.ai.context_builders import (
                portfolio_record_and_rank,
            )
            wins, losses, ties, pf, rank = portfolio_record_and_rank(
                ctx, rid, roster)

            from dashboard_services.portfolio_board import odds_for_ctx
            playoff_odds = (odds_for_ctx(ctx, platform, rid) or {}).get("pct")

            league = ctx.get("league") or {}
            settings = league.get("settings") or {}
            playoff_spots = _i(settings.get("playoff_teams"))

            from dashboard_services.display_names import team_label_from_user
            owner_id = str(roster.get("owner_id") or "")
            owner = next((u for u in (ctx.get("users") or [])
                          if str(u.get("user_id") or "") == owner_id), None)
            team_name = team_label_from_user(owner, roster, fallback="")

            players_index = ctx.get("players_index") or {}
            roster_players = []
            for pid in (roster.get("players") or []):
                meta = players_index.get(str(pid)) or {}
                nm = str(meta.get("name") or "").strip()
                if nm:
                    roster_players.append(
                        {"name": nm, "pos": str(meta.get("pos") or "")})

            entry = {
                **base,
                "loaded": True,
                "name": league.get("name") or base["name"],
                "team_name": team_name,
                "wins": wins, "losses": losses, "ties": ties, "pf": pf,
                "rank": rank,
                "total_teams": int(ctx.get("total_rosters")
                                   or len(rosters) or 0),
                "playoff_spots": playoff_spots,
                "playoff_odds": playoff_odds,
                "title_odds": _title_odds_for_ctx(ctx, platform, rid),
                "postseason": _postseason_finish_for(
                    ctx, platform, league_id, lg_season, rid,
                    account_id=account_id),
                "roster_players": roster_players,
                "next_matchup": _next_matchup_for(ctx, team_name),
                "draft_picks": _viewer_draft_picks(platform, league_id,
                                                   lg_season, rid),
            }
            out.append(entry)
        except Exception:
            logger.debug("[my-season] league load failed %s/%s",
                         platform, league_id, exc_info=True)
            out.append(base)
    return out


def _viewer_draft_picks(platform, league_id, season, roster_id) -> list[dict]:
    """The viewer's graded draft picks from the existing draft recap
    payload (app._draft_recap_payload). [] when the recap has no graded
    board for the league (no draft, auction, or no stats yet)."""
    try:
        from app import _draft_recap_payload
        payload = _draft_recap_payload(platform, league_id, season) or {}
    except Exception:
        return []
    if payload.get("status") != "ok":
        return []
    mode = str(payload.get("mode") or "")
    picks = []
    for row in (payload.get("picks") or payload.get("rows") or []):
        if str(row.get("roster_id")) != str(roster_id):
            continue
        if row.get("delta_pick") is None:
            continue
        # Unified pool finish (claims audit, 2026-12-28): the graded
        # finish is the within-drafted-pool rank in every mode; the
        # class_finish fallback covers pre-unification payloads.
        finish = row.get("pool_finish")
        if finish is None:
            finish = row.get("class_finish")
        finish_label = ""
        if finish not in (None, ""):
            finish_label = f"{row.get('pos')}{finish}"
        picks.append({
            "name": str(row.get("name") or ""),
            "pos": str(row.get("pos") or ""),
            "delta_pick": row.get("delta_pick"),
            "round": row.get("round"),
            "label": str(row.get("label") or ""),
            "draft_pos_rank": row.get("draft_pos_rank"),
            "finish_label": finish_label,
        })
    return picks
