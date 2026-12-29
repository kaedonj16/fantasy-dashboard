"""Bracket progression animation hooks (follow-up to the bracket-set
week build, PR #3670).

Kaedon approved the animation mock 2026-12-15: on the Weekly Recap
Playoff Bracket section and the Weekly Wrapped bracket slide, the
games that went final in the viewed week animate (FINAL pill, loser
strike, winner lift-and-slam into its slot); earlier rounds arrive
settled. The championship is a hidden veil card that drops in place
at center screen only when the champion was decided in the viewed
week, and no champion card exists on these surfaces before a
champion exists. History (no anim_week) renders byte-identical
static output.

These tests pin the server-side hooks app.js plays from: which
matches carry data-pb-anim-match, the slot linkage attributes, the
champion veil's presence/absence, and the two-week-round gating.
Fixture league mirrors tests/test_playoff_bracket_set_week.py: 8
teams, playoffs start Week 14, 6-team field (top 2 bye).
"""
import re
from unittest import mock

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as app_module  # noqa: E402
from dashboard_services import service  # noqa: E402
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


def _games(week):
    jitter = float((week % 3) - 1)
    return [(mi + 1, a, BASE[a] + jitter, b, BASE[b] + jitter)
            for mi, (a, b) in enumerate(ROUNDS[(week - 1) % 7])]


QF_GAMES = [(1, 3, 131.0, 6, 103.0), (2, 4, 127.0, 5, 123.0)]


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


def _bracket(qf=False, sf=False, fin=False):
    """The 6-team bracket; each flag decides that round (Charlie and
    Delta win the quarters, Alpha and Charlie the semis, Charlie the
    final)."""
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "t1_from": None,
         "t2_from": None, "w": 3 if qf else None, "l": 6 if qf else None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "t1_from": None,
         "t2_from": None, "w": 4 if qf else None, "l": 5 if qf else None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t1_from": None,
         "t2_from": {"w": 2}, "w": 1 if sf else None,
         "l": 4 if sf else None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t1_from": None,
         "t2_from": {"w": 1}, "w": 3 if sf else None,
         "l": 2 if sf else None},
        {"r": 3, "m": 5, "t1": None, "t2": None, "t1_from": {"w": 3},
         "t2_from": {"w": 4}, "w": 3 if fin else None,
         "l": 1 if fin else None},
    ]


def _render(bracket, as_of, anim_week, start=14, settings=None):
    spans = service.playoff_round_week_spans(
        start, [1, 2, 3], settings or {})
    return service.playoff_bracket(
        bracket, {str(i): NAMES[i] for i in range(1, 9)}, {},
        seed_map={str(i): i for i in range(1, 9)},
        team_meta={str(i): {"name": NAMES[i], "avatar": ""}
                   for i in range(1, 9)},
        playoff_week_start=start, round_weeks=spans or None,
        as_of_week=as_of, anim_week=anim_week)


def _anim_matches(html):
    return re.findall(r"data-pb-anim-match='([^']+)'", html)


# ── renderer hooks: only the viewed week's finals animate ───────────────

def test_quarterfinal_week_hooks_only_quarterfinals():
    html = _render(_bracket(qf=True), as_of=14, anim_week=14)
    assert "pb-wrap--anim" in html
    assert "data-pb-anim-week='14'" in html
    # Both quarterfinals carry hooks, in both trees (desktop + phone).
    assert sorted(set(_anim_matches(html))) == ["1", "2"]
    assert _anim_matches(html).count("1") == 2
    assert "data-pb-round='1'" in html
    assert "data-pb-winner='3'" in html  # Charlie
    assert "data-pb-loser='6'" in html   # Foxtrot
    assert "data-pb-final-pill" in html
    # The advanced winner's semifinal slot links back to its game; the
    # Winner-of placeholder it replaced is NOT in the static render
    # (app.js re-derives it from the feeder card at play time).
    assert "data-pb-slot-for='1'" in html
    assert "data-pb-slot-for='2'" in html
    assert "Winner of Game 1" not in html
    # No champion yet: no veil, and no champion card on this surface.
    assert "data-pb-champ-veil" not in html
    assert "pb-col--champ" not in html
    assert "<div class='pb-champ'>" not in html


def test_bracket_set_week_has_no_hooks_and_no_champ_card():
    html = _render(_bracket(), as_of=13, anim_week=13)
    assert "pb-wrap--anim" in html
    assert "data-pb-anim-match" not in html
    assert "data-pb-champ-veil" not in html
    assert "pb-col--champ" not in html
    assert "<div class='pb-champ'>" not in html
    # The bracket itself is otherwise the settled static render.
    assert "Winner of Game 1" in html
    assert "Winner of Semifinal 1" in html


def test_semifinal_week_hooks_only_semifinals():
    html = _render(_bracket(qf=True, sf=True), as_of=15, anim_week=15)
    assert sorted(set(_anim_matches(html))) == ["3", "4"]
    assert "data-pb-round='2'" in html
    # The quarterfinals arrived settled: struck, advanced, unhooked.
    assert "pb-trow--loser" in html
    # Champion not decided yet: no veil, no champ card.
    assert "data-pb-champ-veil" not in html
    assert "<div class='pb-champ'>" not in html


def test_championship_week_veil_and_final_hook_only():
    html = _render(_bracket(qf=True, sf=True, fin=True), as_of=16,
                   anim_week=16)
    assert sorted(set(_anim_matches(html))) == ["5"]
    assert "data-pb-round='3'" in html
    # The hidden champion veil carries the champion's production card.
    assert "data-pb-champ-veil" in html
    veil = html.split("data-pb-champ-veil")[1]
    assert "pb-champ--veil" in veil
    assert "Charlie" in veil
    # The in-tree champ slot still names the champion statically.
    assert "<div class='pb-champ'>" in html


def test_champion_decided_in_an_earlier_week_is_static():
    # Viewing the semifinal week after the final is already in the
    # data: the champion exists (static slot), but no veil and no
    # final hook -- it was not decided in THIS week.
    html = _render(_bracket(qf=True, sf=True, fin=True), as_of=16,
                   anim_week=15)
    assert sorted(set(_anim_matches(html))) == ["3", "4"]
    assert "data-pb-champ-veil" not in html
    assert "<div class='pb-champ'>" in html


def test_no_anim_week_is_the_static_render():
    html = _render(_bracket(), as_of=13, anim_week=None)
    assert "pb-wrap--anim" not in html
    assert "data-pb-anim" not in html
    assert "data-pb-slot" not in html
    assert "data-pb-team" not in html
    assert "data-pb-final-pill" not in html
    # History keeps its TBD champion slot.
    assert "<div class='pb-champ'>" in html
    assert "pb-col--champ" in html


def test_two_week_round_hooks_only_in_its_final_week():
    settings = {"playoff_round_type": 2}
    bracket = _bracket(qf=True)
    mid = _render(bracket, as_of=16, anim_week=15, start=15,
                  settings=settings)
    assert "data-pb-anim-match" not in mid
    done = _render(bracket, as_of=16, anim_week=16, start=15,
                   settings=settings)
    assert sorted(set(_anim_matches(done))) == ["1", "2"]


# ── _ctx_playoff_bracket forwards the viewed week ────────────────────────

def _fake_get_bracket(bracket):
    def _get(platform, league_id, bracket_type, season=None):
        return bracket if bracket_type == "winners" else []
    return _get


def _ctx(with_playoffs=True):
    return {
        "platform": "sleeper", "season": 2026, "league_id": "BRACKET-L",
        "df_weekly": _df_weekly(with_playoffs),
        "roster_map": dict(NAMES),
        "league": {"name": "Bracket Fixture League",
                   "settings": dict(SETTINGS)},
        "league_settings": dict(SETTINGS),
    }


def test_ctx_view_week_drives_hooks(monkeypatch):
    monkeypatch.setattr(H, "get_bracket",
                        _fake_get_bracket(_bracket(qf=True)))
    html = H._ctx_playoff_bracket(_ctx(), view_week=14)["html"]
    assert "pb-wrap--anim" in html
    assert sorted(set(_anim_matches(html))) == ["1", "2"]
    earlier = H._ctx_playoff_bracket(_ctx(), view_week=13)["html"]
    assert "data-pb-anim-match" not in earlier
    plain = H._ctx_playoff_bracket(_ctx())["html"]
    assert "pb-wrap--anim" not in plain
    assert "<div class='pb-champ'>" in plain


def _bracket_with_placement(qf=False, sf=False, fin=False):
    """The fixture bracket plus Sleeper's placement games: the 5th
    Place game fed by the quarterfinal losers (round 2) and the 3rd
    Place game fed by the semifinal losers (round 3, the final's own
    round and week)."""
    b = _bracket(qf=qf, sf=sf, fin=fin)
    b.append({"r": 2, "m": 6, "t1": None, "t2": None,
              "t1_from": {"l": 1}, "t2_from": {"l": 2},
              "w": 6 if qf else None, "l": 3 if qf else None, "p": 5})
    b.append({"r": 3, "m": 7, "t1": None, "t2": None,
              "t1_from": {"l": 3}, "t2_from": {"l": 4},
              "w": 4 if fin else None, "l": 2 if fin else None, "p": 3})
    return b


def _df_through_finals():
    """The QF fixture frame extended with week 15/16 rows, so the
    ctx render's as-of week reaches the championship week."""
    rows = []
    for week in (15, 16):
        for mid, a, pa, b, pb in _games(week):
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": week, "matchup_id": mid,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})
    return pd.concat([_df_weekly(True), pd.DataFrame(rows)],
                     ignore_index=True)


def test_ctx_placement_games_absent_and_never_animate(monkeypatch):
    """Kaedon, 2026-12-15: the placement games are cut from the Recap
    / Wrapped surfaces entirely, so there is nothing for the
    animation to hook -- not even the 3rd Place game, which shares
    the championship's round and week. Only the final animates."""
    monkeypatch.setattr(
        H, "get_bracket",
        _fake_get_bracket(_bracket_with_placement(qf=True, sf=True,
                                                  fin=True)))
    ctx = _ctx()
    ctx["df_weekly"] = _df_through_finals()
    html = H._ctx_playoff_bracket(ctx, view_week=16)["html"]
    assert "pb-places" not in html
    assert "3rd Place" not in html
    assert "5th Place" not in html
    assert sorted(set(_anim_matches(html))) == ["5"]
    assert "data-pb-champ-veil" in html


def test_wrapped_bracket_slide_carries_hooks(monkeypatch):
    monkeypatch.setattr(H, "get_bracket",
                        _fake_get_bracket(_bracket(qf=True)))
    slide = H._wrapped_bracket_slide(_ctx(), 14)
    assert slide is not None
    assert sorted(set(_anim_matches(slide["bracket_html"]))) == ["1", "2"]


# ── Weekly Recap surface ─────────────────────────────────────────────────

def _recap_ctx(with_playoffs=False):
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


def _recap_body(ctx, week, monkeypatch, bracket):
    monkeypatch.setattr(H, "get_bracket", _fake_get_bracket(bracket))
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency",
            return_value={"by_rid": {}, "state": "complete",
                          "completed_weeks": [], "incomplete": {}}):
        with app_module.app.test_request_context("/"):
            return recap_page.build_recap_body(ctx, selected_week=week,
                                               generic=True)


def _bracket_segment(body):
    return body.split("recap-playoff-bracket")[1].split("</section>")[0]


def test_recap_quarterfinal_week_bracket_animates(monkeypatch):
    body = _recap_body(_recap_ctx(with_playoffs=True), 14, monkeypatch,
                       _bracket(qf=True))
    seg = _bracket_segment(body)
    assert "pb-wrap--anim" in seg
    assert "data-pb-anim-week='14'" in seg
    assert sorted(set(_anim_matches(seg))) == ["1", "2"]
    assert "data-pb-champ-veil" not in seg
    assert "<div class='pb-champ'>" not in seg


def _standings_card_rows(body):
    # Mock board markup (2026-12-23): the standings card is the first
    # recap-rank-card; rows carry st-wl / st-pf-num cells.
    seg = body.split('<div class="card recap-rank-card rcx-rank-card">')[1]
    seg = seg.split('<div class="card recap-rank-card rcx-rank-card">')[0]
    rows = {}
    for chunk in seg.split('<div class="st-row')[1:]:
        rid = chunk.split('data-rid="')[1].split('"')[0]
        rows[rid] = {
            "cls": chunk.split('"')[0],
            "record": chunk.split('<div class="st-wl">')[1].split("</div>")[0],
            "pf": chunk.split('<span class="st-pf-num">')[1].split("</span>")[0],
        }
    return rows


def test_recap_playoff_week_standings_are_the_final_regular_season(
        monkeypatch):
    # Week 14 is the quarterfinal week in this fixture (playoffs start
    # Week 14): the Recap standings must stay the final regular-season
    # table (through Week 13) instead of counting the playoff games.
    # The two teams outside the field (Golf 7, Hotel 8) are NOT struck
    # through or dimmed in the standings table itself (Kaedon,
    # 2026-12-29: the Standings page and the approved mock keep
    # eliminated standings rows at full opacity, marked only by the
    # grey Out pill); the same no-strike ruling was extended to the
    # Power Rankings card on the visual pass later that day.
    wk14 = _recap_body(_recap_ctx(with_playoffs=True), 14, monkeypatch,
                       _bracket(qf=True))
    wk13 = _recap_body(_recap_ctx(), 13, monkeypatch, _bracket())
    rows14, rows13 = _standings_card_rows(wk14), _standings_card_rows(wk13)
    assert rows14.keys() == rows13.keys()
    for rid in rows14:
        assert rows14[rid]["record"] == rows13[rid]["record"], rid
        assert rows14[rid]["pf"] == rows13[rid]["pf"], rid
    for rid in rows14:
        assert "rc-power-out" not in rows14[rid]["cls"], rid
    assert "Final standings" in wk14
    assert "Final standings" not in wk13


def test_recap_bracket_set_week_no_hooks_no_champ_card(monkeypatch):
    body = _recap_body(_recap_ctx(), 13, monkeypatch, _bracket())
    seg = _bracket_segment(body)
    assert "pb-wrap--anim" in seg
    assert "data-pb-anim-match" not in seg
    assert "data-pb-champ-veil" not in seg
    assert "<div class='pb-champ'>" not in seg
    assert "Winner of Semifinal 1" in seg


# ── scores decide when the feed recorded no winner ──────────────────────
# Sleeper left Blackedraw's 2026 winners bracket w/l null after Week 15
# was final (verified live 2026-12-22): the Round 1 scores were on the
# cards, but nothing struck, advanced, or animated. When the round is
# complete, the match's own final scores decide instead.

QF_SCORES = {1: {"t1_score": 131.0, "t2_score": 103.0},
             2: {"t1_score": 127.0, "t2_score": 123.0}}


def _render_scored(bracket, scores, as_of, anim_week, start=14,
                   settings=None):
    spans = service.playoff_round_week_spans(
        start, [1, 2, 3], settings or {})
    return service.playoff_bracket(
        bracket, {str(i): NAMES[i] for i in range(1, 9)}, {},
        match_scores=scores,
        seed_map={str(i): i for i in range(1, 9)},
        team_meta={str(i): {"name": NAMES[i], "avatar": ""}
                   for i in range(1, 9)},
        playoff_week_start=start, round_weeks=spans or None,
        as_of_week=as_of, anim_week=anim_week)


def test_scores_decide_when_feed_records_no_winner():
    html = _render_scored(_bracket(), QF_SCORES, as_of=14, anim_week=14)
    # Both quarterfinals animate and advance on their final scores:
    # Charlie (131) over Foxtrot, Delta (127) over Echo.
    assert sorted(set(_anim_matches(html))) == ["1", "2"]
    assert "data-pb-winner='3'" in html  # Charlie
    assert "data-pb-winner='4'" in html  # Delta
    assert "pb-trow--loser" in html
    assert "Winner of Game 1" not in html
    assert "Winner of Game 2" not in html
    assert "data-pb-slot-for='1'" in html
    assert "data-pb-slot-for='2'" in html


def test_scores_do_not_decide_a_tied_game():
    tied = {1: {"t1_score": 120.0, "t2_score": 120.0},
            2: {"t1_score": 127.0, "t2_score": 123.0}}
    html = _render_scored(_bracket(), tied, as_of=14, anim_week=14)
    assert sorted(set(_anim_matches(html))) == ["2"]
    assert "data-pb-winner='3'" not in html  # Charlie's game stayed tied
    assert "Winner of Game" in html  # its semifinal slot stayed a placeholder


def test_scores_do_not_decide_mid_round():
    # A two-week quarterfinal round: after its first week the scores
    # are in but the round is not complete, so nothing decides yet.
    settings = {"playoff_round_type": 2}
    html = _render_scored(_bracket(), QF_SCORES, as_of=14, anim_week=14,
                          settings=settings)
    assert "data-pb-anim-match" not in html
    assert "Winner of Game 1" in html
    done = _render_scored(_bracket(), QF_SCORES, as_of=15, anim_week=15,
                          settings=settings)
    assert sorted(set(_anim_matches(done))) == ["1", "2"]


def test_scores_never_decide_without_round_spans():
    # No round_weeks / as_of (the History / Standings call shape): the
    # recorded w/l fields stay the only decision input, scores or not.
    html = service.playoff_bracket(
        _bracket(), {str(i): NAMES[i] for i in range(1, 9)}, {},
        match_scores=QF_SCORES,
        seed_map={str(i): i for i in range(1, 9)},
        playoff_week_start=14)
    assert "Winner of Game 1" in html
    assert "pb-trow--loser" not in html


# ── the JS/CSS half of the feature is present ────────────────────────────

def test_animation_assets_present():
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    css = (root / "static" / "dashboard.css").read_text()
    assert ".pb-champ-veil" in css
    assert "@keyframes pbStrikeDraw" in css
    assert "@keyframes pbChampDrop" in css
    assert ".pb-anim-flyer" in css
    js = (root / "static" / "app.js").read_text()
    assert "brInitBracketAnims" in js
    assert "data-pb-anim-match" in js
    assert "pbPlayChampion" in js


def test_flyer_is_wrap_anchored_not_viewport_fixed():
    # Regression (Kaedon, 2026-12-29): scrolling mid-flight carried the
    # winner chip with the viewport because the flyer was position:fixed
    # at body level with viewport coordinates. The flyer must live
    # inside the bracket wrap in wrap-local coordinates so it shares
    # the bracket's scroll context on Recap and Wrapped alike.
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    css = (root / "static" / "dashboard.css").read_text()
    m = re.search(r"\.pb-anim-flyer\s*\{([^}]*)\}", css)
    assert m, "flyer rule missing"
    assert "position: absolute" in m.group(1)
    assert "position: fixed" not in m.group(1)
    js = (root / "static" / "app.js").read_text()
    fly = js[js.index("function pbFlyWinner"):js.index("function pbRevealPill")]
    assert "wrap.appendChild(flyer)" in fly
    assert "document.body.appendChild(flyer)" not in fly
    assert "wrapRect" in fly  # positioned from the wrap's own rect
