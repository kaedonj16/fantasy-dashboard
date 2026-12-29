"""Weekly Recap redesign (Kaedon, 2026-12-22): the mock's settled calls
on the production page.

- Header actions are production's (selector, Weekly Wrapped launcher,
  History, Share), moved into a slim navy hero: no second pale bar, the
  eyebrow carries phase/round only (never the week a third time), and
  the hero stat strip uses one label/value template with hairline
  dividers instead of pills.
- Regular weeks gain a Luck check (single-week all-play vs the actual
  result), a Last 3 Form rail card, PA in the standings rows, and a
  waiver-impact line in League Activity.
- Playoff weeks with a verified field: the bracket takes the front of
  the page, the scoreboard section is gone, the glance award cards are
  gone, the standings carry Status pills and the Playoff line, and the
  frozen Final standings label stays.
"""
from unittest import mock

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as app_module  # noqa: E402
from dashboard_services.pages import history_page as H  # noqa: E402
from dashboard_services.pages import recap_page  # noqa: E402
from dashboard_services.service import finalize_team_stats  # noqa: E402

NAMES = {1: "Alpha", 2: "Bravo", 3: "Charlie", 4: "Delta",
         5: "Echo", 6: "Foxtrot", 7: "Golf", 8: "Hotel"}
BASE = {i: 130.0 - 4.0 * (i - 1) for i in range(1, 9)}
SETTINGS = {"playoff_week_start": 14, "playoff_teams": 6}


def _rr_rounds(n=8):
    arr = list(range(1, n + 1))
    rounds = []
    for _ in range(n - 1):
        rounds.append([(arr[i], arr[n - 1 - i]) for i in range(n // 2)])
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]
    return rounds


ROUNDS = _rr_rounds()
QF_GAMES = [(1, 3, 131.0, 6, 103.0), (2, 4, 127.0, 5, 123.0)]


def _games(week):
    jitter = float((week % 3) - 1)
    return [(mi + 1, a, BASE[a] + jitter, b, BASE[b] + jitter)
            for mi, (a, b) in enumerate(ROUNDS[(week - 1) % 7])]


def _df_weekly(with_playoffs=False):
    rows = []
    for week in range(1, 14):
        for mid, a, pa, b, pb in _games(week):
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": week, "matchup_id": mid,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})
    if with_playoffs:
        for mid, a, pa, b, pb in QF_GAMES:
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": 14, "matchup_id": mid,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})
    return pd.DataFrame(rows)


def _matchups_by_week(with_playoffs=False):
    def side(rid, pts):
        return {"roster_id": str(rid), "name": NAMES[rid],
                "username": NAMES[rid], "pts_total": float(pts),
                "starters": [], "bench": [], "avatar": "",
                "lineup_is_historical": True}

    by_week = {}
    for week in range(1, 14):
        by_week[week] = [{"matchup_id": mid, "left": side(a, pa),
                          "right": side(b, pb)}
                         for mid, a, pa, b, pb in _games(week)]
    if with_playoffs:
        by_week[14] = [{"matchup_id": mid, "left": side(a, pa),
                        "right": side(b, pb)}
                       for mid, a, pa, b, pb in QF_GAMES]
    return by_week


def _bracket(decided=True):
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "t1_from": None, "t2_from": None,
         "w": 3 if decided else None, "l": 6 if decided else None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "t1_from": None, "t2_from": None,
         "w": 4 if decided else None, "l": 5 if decided else None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t1_from": None,
         "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t1_from": None,
         "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None, "t1_from": {"w": 3},
         "t2_from": {"w": 4}, "w": None, "l": None},
    ]


def _ctx(with_playoffs=False):
    df = _df_weekly(with_playoffs)
    mbw = _matchups_by_week(with_playoffs)
    latest = 14 if with_playoffs else 13
    return {
        "platform": "sleeper", "season": 2026, "league_id": "BRACKET-L",
        "resolved_league_id": "BRACKET-L",
        "df_weekly": df, "roster_map": dict(NAMES), "users": [],
        "league": {"name": "Bracket Fixture League",
                   "settings": dict(SETTINGS)},
        "league_settings": dict(SETTINGS),
        "rosters": [{"roster_id": i, "owner_id": str(i), "players": [],
                     "starters": [],
                     "settings": {"wins": 0, "losses": 0, "ties": 0,
                                  "fpts": 0, "fpts_decimal": 0}}
                    for i in range(1, 9)],
        "matchups_by_week": mbw,
        "roster_positions": ["QB", "RB", "WR", "FLEX"],
        "players_index": {}, "players_map": {}, "model_value_table": [],
        "team_stats": finalize_team_stats(df, {}, mbw, [], latest),
        "current_week": latest + 1,
    }


def _body(ctx, week, monkeypatch, bracket=None):
    if bracket is not None:
        def _get(platform, league_id, bracket_type, season=None):
            return bracket if bracket_type == "winners" else []
        monkeypatch.setattr(H, "get_bracket", _get)
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency",
            return_value={"by_rid": {}, "state": "complete",
                          "completed_weeks": [], "incomplete": {}}):
        with app_module.app.test_request_context("/"):
            return recap_page.build_recap_body(ctx, selected_week=week,
                                               generic=True)


def test_regular_week_keeps_header_scoreboard_and_gains_context(monkeypatch):
    body = _body(_ctx(), 13, monkeypatch)
    # Header actions preserved exactly as production has them.
    assert "Week 13 Recap" in body
    assert "Weekly Wrapped" in body
    assert "recap-history-link" in body
    assert 'id="recapShareBtn"' in body
    # Scoreboard and glance cards stay in a regular week.
    assert "recap-scoreboard-section" in body
    assert "High score" in body
    # Luck check: single-week all-play against the actual result.
    assert "Luck check" in body
    assert "against the whole league" in body
    # Last 3 Form rail card on the latest week.
    assert "Last 3 Form" in body
    # Standings carries separate PF and PA columns.
    assert '<span class="rcx-th-r">PF</span>' in body
    assert '<span class="rcx-th-r rcx-th-pa">PA</span>' in body
    assert "st-pa-num" in body


def test_hero_is_the_only_header_and_carries_the_stat_strip(monkeypatch):
    body = _body(_ctx(), 13, monkeypatch)
    # One header only: the slim navy hero. The old pale bar (page-head
    # title in a flex row above the content) is gone.
    assert 'class="recap-hero"' in body
    assert 'class="page-head-title"' not in body
    # Controls live inside the hero, on the title's row.
    hero = body.split('class="recap-hero"')[1].split("</header>")[0]
    assert "Week 13 Recap" in hero
    assert "Weekly Wrapped" in hero
    assert "recap-history-link" in hero
    assert 'id="recapShareBtn"' in hero
    # Eyebrow is phase only: the week is stated by the title and the
    # selector, never a third time.
    assert "Regular Season" in hero
    assert hero.count("Week 13") == 2  # title + selected option label
    # Stat strip: one shared label/value template, no pills.
    assert "rc-hstat" in hero
    assert "League avg" in hero
    assert "Total points" in hero
    assert "Games" in hero


def test_playoff_hero_names_the_round_and_who_advanced(monkeypatch):
    body = _body(_ctx(with_playoffs=True), 14, monkeypatch,
                 bracket=_bracket(decided=True))
    hero = body.split('class="recap-hero"')[1].split("</header>")[0]
    # Round name from the shared helper: round 1 of a confirmed 3-round
    # bracket; the week itself is not repeated in the eyebrow.
    assert "Playoffs · Round 1" in hero
    # QF winners Charlie and Delta move on to the semifinals; the two
    # losers are done.
    assert "Charlie and Delta move on to the semifinals" in hero
    assert "Foxtrot and Echo are done" in hero
    # Playoff stat strip: this round's games and the teams still alive
    # (6 in the field, 2 recorded losses).
    assert "Still alive" in hero
    assert '<span class="rc-hstat-value">4</span>' in hero


def test_playoff_week_bracket_fronts_page_and_scoreboard_is_gone(monkeypatch):
    body = _body(_ctx(with_playoffs=True), 14, monkeypatch,
                 bracket=_bracket(decided=True))
    # Bracket is the front of the page; the scoreboard section is gone.
    assert "recap-playoff-bracket" in body
    assert "recap-scoreboard-section" not in body
    assert body.index("recap-playoff-bracket") < body.index("Final Standings")
    # Glance cards are dropped in a verified playoff week.
    assert "High score" not in body
    assert "Low score" not in body
    # Status pills: Alpha and Bravo had byes, Foxtrot and Echo are out.
    assert 'rc-status rc-status--bye' in body
    assert 'rc-status rc-status--out' in body
    # The standings card carries the Playoff line too, and the frozen
    # final-regular-season label from the #3908 behavior stays.
    standings_seg = body.split("Final standings &middot; seeds locked")[1].split("Power Rankings")[0]
    assert "pp-cut" in standings_seg
    assert "Final standings" in body


def test_waiver_impact_line_credits_the_adding_team(monkeypatch):
    ctx = _ctx()
    # Charlie (rid 3) started player p1 for 21.5 in Week 13.
    for m in ctx["matchups_by_week"][13]:
        for side in (m["left"], m["right"]):
            if side["roster_id"] == "3":
                side["starters"] = [{"pid": "p1", "name": "Added Guy",
                                     "pos": "WR", "nfl": "KC", "pts": 21.5}]
    ctx["activity_df"] = pd.DataFrame([{
        "kind": "waiver", "week": 13, "ts": None,
        "data": {"rid": "3", "name": "Charlie", "avatar": "",
                 "adds": [{"pid": "p1", "name": "Added Guy", "pos": "WR",
                           "team": "KC", "age": 24}]},
    }])
    monkeypatch.setattr(app_module, "has_premium_for_viewer",
                        lambda *a, **k: False)
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency",
            return_value={"by_rid": {}, "state": "complete",
                          "completed_weeks": [], "incomplete": {}}):
        with app_module.app.test_request_context("/"):
            body = recap_page.build_recap_body(ctx, selected_week=13)
    assert 'rc-act-kind--waiver">Add<' in body
    assert "Started &middot; scored 21.5" in body


# ── League / My Team toggle ─────────────────────────────────────────────
# The toggle and the personal view are viewer-build content only: the
# generic cached body carries an empty slot plus the section-API URL,
# never the control or any personal cut. The view itself is the
# viewer's own matchup / lineup review / team context, from the same
# data the league view renders.

_EMPTY_EFF = {"by_rid": {}, "state": "complete",
              "completed_weeks": [], "incomplete": {}}


def _viewer_body(ctx, week, rid, monkeypatch, bracket=None, eff=None):
    if bracket is not None:
        def _get(platform, league_id, bracket_type, season=None):
            return bracket if bracket_type == "winners" else []
        monkeypatch.setattr(H, "get_bracket", _get)
    monkeypatch.setattr(app_module, "has_premium_for_viewer",
                        lambda *a, **k: False)
    snap = {"viewer_roster_id": rid} if rid else {}
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency",
            return_value=eff if eff is not None else _EMPTY_EFF):
        with app_module.app.test_request_context("/"):
            return recap_page.build_recap_body(
                ctx, selected_week=week, viewer_snapshot=snap,
                defer_activity=True)


def _myteam(body):
    if "<!--recap-myteam-start-->" not in body:
        return ""
    return body.split("<!--recap-myteam-start-->", 1)[1].split(
        "<!--recap-myteam-end-->", 1)[0]


def _set_lineup(ctx, week, rid, starters, bench):
    for m in ctx["matchups_by_week"][week]:
        for side in (m["left"], m["right"]):
            if side["roster_id"] == str(rid):
                side["starters"] = starters
                side["bench"] = bench
                return
    raise AssertionError(f"no side for rid {rid} in week {week}")


def _p(pid, name, pos, pts, nfl="KC"):
    return {"pid": pid, "name": name, "pos": pos, "nfl": nfl, "pts": pts}


def test_myteam_toggle_and_view_only_in_viewer_build(monkeypatch):
    generic = _body(_ctx(), 13, monkeypatch)
    # Generic (cached) body: no toggle, no personal view — just the
    # slot and the per-viewer API the client fills it from. (The client
    # script legitimately names the classes as selectors; the rendered
    # markup must not carry them.)
    assert 'class="recap-view-toggle"' not in generic
    assert 'class="recap-view recap-view-myteam"' not in generic
    assert "data-recap-myteam-slot" in generic
    assert "/api/recap-my-team" in generic
    # League default is unchanged.
    assert "recap-scoreboard-section" in generic

    body = _viewer_body(_ctx(), 13, "3", monkeypatch)
    hero = body.split('class="recap-hero"')[1].split("</header>")[0]
    assert "recap-view-toggle" in hero
    assert 'data-recap-view="league"' in hero
    assert 'data-recap-view="mine"' in hero
    view = _myteam(body)
    assert view
    assert 'data-hero-eyebrow="My Team"' in view
    assert "Your Matchup" in view
    assert "Charlie" in view

    # No viewer team, no toggle and no view.
    anon = _viewer_body(_ctx(), 13, None, monkeypatch)
    assert 'class="recap-view-toggle"' not in anon
    assert not _myteam(anon)
    stranger = _viewer_body(_ctx(), 13, "99", monkeypatch)
    assert 'class="recap-view-toggle"' not in stranger
    assert not _myteam(stranger)


def test_myteam_view_is_the_viewers_own_cut(monkeypatch):
    ctx = _ctx()
    _set_lineup(ctx, 13, 3,
                starters=[_p("c1", "Charlie QB", "QB", 20.0),
                          _p("c2", "Charlie RB", "RB", 10.0),
                          _p("c3", "Charlie WR", "WR", 12.0),
                          _p("c4", "Charlie Flex", "RB", 8.0)],
                bench=[_p("c9", "Charlie Gem", "WR", 25.0),
                       _p("c8", "Charlie Bench RB", "RB", 4.0)])
    _set_lineup(ctx, 13, 4,
                starters=[_p("d1", "Delta QB", "QB", 18.0),
                          _p("d2", "Delta RB", "RB", 9.0),
                          _p("d3", "Delta WR", "WR", 11.0),
                          _p("d4", "Delta Flex", "RB", 7.0)],
                bench=[_p("d9", "Delta Gem", "WR", 22.0)])
    eff = {"by_rid": {"3": {"weeks": [{"week": 13, "eff": 80.0,
                                       "actual": 120.0, "optimal": 150.0}]}},
           "state": "complete", "completed_weeks": [], "incomplete": {}}
    view = _myteam(_viewer_body(ctx, 13, "3", monkeypatch, eff=eff))
    # Your lineup: started vs optimal from the efficiency row.
    assert "Your Lineup Review" in view
    assert "120.0 / 150.0 possible" in view
    # Your bench gem and your missed opportunity (the gem should have
    # started over the flex).
    assert "Charlie Gem" in view
    assert "Missed Opportunity" in view
    assert "Charlie Flex" in view
    # Your team context: standing and points for.
    assert "Your Team" in view
    assert "Points for" in view
    # Another team's personal cut never leaks into your view.
    assert "Delta Gem" not in view

    other = _myteam(_viewer_body(ctx, 13, "4", monkeypatch, eff=eff))
    assert "Delta Gem" in other
    assert "Charlie Gem" not in other


def _p_proj(pid, name, pos, pts, proj, nfl="KC"):
    p = _p(pid, name, pos, pts, nfl)
    p["projected_pts"] = proj
    p["projection_is_historical"] = True
    return p


def test_myteam_full_lineup_review_rail_and_header_stats(monkeypatch):
    ctx = _ctx()
    _set_lineup(ctx, 13, 3,
                starters=[_p_proj("c1", "Charlie QB", "QB", 20.0, 18.0),
                          _p_proj("c2", "Charlie RB", "RB", 10.0, 12.0),
                          _p_proj("c3", "Charlie WR", "WR", 12.0, 12.0),
                          _p_proj("c4", "Charlie Flex", "RB", 8.0, 9.0)],
                bench=[_p("c9", "Charlie Gem", "WR", 25.0),
                       _p("c8", "Charlie Bench RB", "RB", 4.0)])
    _set_lineup(ctx, 13, 4,
                starters=[_p_proj("d1", "Delta QB", "QB", 18.0, 17.0),
                          _p_proj("d2", "Delta RB", "RB", 9.0, 9.0),
                          _p_proj("d3", "Delta WR", "WR", 11.0, 10.0),
                          _p_proj("d4", "Delta Flex", "RB", 7.0, 7.0)],
                bench=[_p("d9", "Delta Gem", "WR", 22.0)])
    ctx["activity_df"] = pd.DataFrame([
        {"kind": "waiver", "week": 13, "ts": None,
         "data": {"rid": "3", "name": "Charlie", "avatar": "",
                  "adds": [{"pid": "x1", "name": "Charlie Add", "pos": "WR",
                            "team": "KC", "age": 24}]}},
        {"kind": "waiver", "week": 13, "ts": None,
         "data": {"rid": "4", "name": "Delta", "avatar": "",
                  "adds": [{"pid": "x2", "name": "Delta Add", "pos": "WR",
                            "team": "KC", "age": 24}]}},
    ])
    ctx["injury_df"] = pd.DataFrame(
        columns=["RosterID", "PlayerID", "Player", "Pos", "NFL", "Team",
                 "Injury", "Status", "Body"])
    eff = {"by_rid": {"3": {"weeks": [{"week": 13, "eff": 80.0,
                                       "actual": 120.0, "optimal": 150.0}]}},
           "state": "complete", "completed_weeks": [], "incomplete": {}}
    view = _myteam(_viewer_body(ctx, 13, "3", monkeypatch, eff=eff))
    # Full lineup review: every starter slot with proj + vs-proj delta.
    assert "Starters" in view
    assert "Charlie QB" in view and "Proj 18.0" in view
    assert "+2.0 vs proj" in view and "-2.0 vs proj" in view
    # Bench / optimal / left-on-bench totals from the efficiency row.
    assert "Bench total" in view and "29.0" in view
    assert "Optimal lineup" in view and "150.0" in view
    assert "Left on bench" in view and "30.0" in view
    # Lineup Efficiency, Mine: efficiency, points left, league rank.
    assert "Lineup Efficiency" in view
    assert "#1 of 1" in view
    assert "Points left" in view
    # Weekly Story, My Team: top carrier only from his own starters.
    assert "Weekly Story" in view
    assert "led your team with 20.0 points" in view
    # My Activity: his add only, never the other team's.
    assert "My Activity" in view
    assert "Charlie Add" in view
    assert "Delta Add" not in view
    # My Injuries: the explicit no-Out-starters state.
    assert "My Injuries" in view
    assert "No Out starters" in view
    # Header stat strip: record + seed ride the personal stats, not the
    # league strip.
    assert '<span class="rc-hstat-label">Record</span>' in view
    assert '<span class="rc-hstat-label">Seed</span>' in view


def test_myteam_win_graph_only_from_saved_plays(monkeypatch):
    ctx = _ctx()
    _set_lineup(ctx, 13, 3,
                starters=[_p_proj("c1", "Charlie QB", "QB", 20.0, 18.0)],
                bench=[])
    for m in ctx["matchups_by_week"][13]:
        for side in (m["left"], m["right"]):
            if side["roster_id"] != "3" and side["starters"] == []:
                side["starters"] = [_p_proj("o1", "Opp QB", "QB", 15.0, 16.0)]
    import dashboard_services.win_prob_graph as wpg
    monkeypatch.setattr(wpg, "build_matchup_graph", lambda **k: {
        "points": [
            {"window": "Pregame", "left_prob": 0.55},
            {"window": "Sun 1 PM", "left_prob": 0.40,
             "swing": 0.20,
             "key": {"pid": "c1", "name": "Charlie QB", "side": "left",
                     "pts": 6.0, "text": "Charlie QB 40 yd TD pass"}},
            {"window": "Final", "left_prob": 1.0},
        ]})
    view = _myteam(_viewer_body(ctx, 13, "3", monkeypatch))
    assert "Win % Graph" in view
    assert "Low point: 40% at Sun 1 PM" in view
    assert "Charlie QB 40 yd TD pass" in view

    # No captured plays -> no graph section at all, never a fake line.
    monkeypatch.setattr(wpg, "build_matchup_graph", lambda **k: None)
    view2 = _myteam(_viewer_body(ctx, 13, "3", monkeypatch))
    assert "Win % Graph" not in view2


def test_myteam_eliminated_up_next_fails_closed(monkeypatch):
    ctx = _ctx(with_playoffs=True)
    body = _viewer_body(ctx, 14, "6", monkeypatch, bracket=_bracket(True))
    view = _myteam(body)
    assert "Your season is over" in view
    assert "Make final" not in view
    assert "Win title" not in view
    # League standings and power rows: eliminated teams are not struck
    # through or dimmed in either card (the Standings page treatment,
    # unified across the pair on the 2026-12-29 visual pass).
    assert 'st-row rcx-srow" data-rid="6"' in body
    assert 'rc-power-out' not in body
    # The record rides the shared st-record template, never a bare
    # string that can wrap mid-record.
    assert 'class="st-record"' in body


def test_recap_rail_uses_measured_bottom_stick():
    from pathlib import Path
    css = Path("static/dashboard.css").read_text()
    assert "calc(100dvh - var(--rail-h, 1400px) - 16px)" in css
    src = Path("dashboard_services/pages/recap_page.py").read_text()
    assert "setProperty('--rail-h'" in src
    assert "MutationObserver" in src
    # No 999px radius anywhere in the recap's own new CSS rules.
    assert ".rc-mt-delta { font-size:11px; font-weight:800; padding:2px 6px; border-radius:var(--radius-sm)" in css


def test_myteam_playoff_headline_and_status(monkeypatch):
    ctx = _ctx(with_playoffs=True)
    bracket = _bracket(decided=True)
    view = _myteam(_viewer_body(ctx, 14, "3", monkeypatch,
                                bracket=bracket))
    # Charlie won his quarterfinal: the personal headline advances him,
    # off the decided bracket games only.
    assert 'data-hero-eyebrow="Playoffs · My Team"' in view
    assert "You move on to the semifinals" in view
    assert "Your Matchup" in view
    assert "Foxtrot" in view
    # His settled status pill rides along (round 1 player, not out).
    assert "rc-status--in" in view

    loser = _myteam(_viewer_body(ctx, 14, "6", monkeypatch,
                                 bracket=bracket))
    # Foxtrot lost: no advancement claim, and the settled Out status.
    assert "You lose to Charlie" in loser
    assert "move on" not in loser.split('data-hero-headline="')[1].split('"')[0]
    assert "rc-status--out" in loser
