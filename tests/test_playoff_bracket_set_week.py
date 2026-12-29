"""Bracket-set week: the final regular-season week knows the playoffs.

Kaedon, 2026-12-15: in the week the bracket is set, the Weekly Wrapped
standings slide becomes "Final standings" (the playoff field, then the
two closest misses muted below the cut line), a new slide carries the
site's own bracket, and the Weekly Recap drops its Playoff Picture for a
full-width Playoff Bracket above Standings & Power Rankings, whose Power
Rankings card gains the production Playoff line with the eliminated
treatment below it. As the playoffs progress the bracket reflects
results: decided games strike the loser (pb-trow--loser, the site's
eliminated treatment) and advance the winner into the next-round slot.

Fixture league: 8 teams, playoffs start Week 14, 6-team field (top 2
bye). Scores are constructed so the standings order is deterministic:
every team shares the same per-week jitter, so the higher base always
wins and PF strictly decreases down the table. Seeds land 1..8 in team
order; Golf (7) and Hotel (8) are the first two out.
"""
import re
from unittest import mock

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as app_module  # noqa: E402
from dashboard_services import service  # noqa: E402
from dashboard_services.ai.weekly_recap import build_weekly_recap_payload  # noqa: E402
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
    """(matchup_id, rid_a, pts_a, rid_b, pts_b) for one regular week."""
    jitter = float((week % 3) - 1)
    return [(mi + 1, a, BASE[a] + jitter, b, BASE[b] + jitter)
            for mi, (a, b) in enumerate(ROUNDS[(week - 1) % 7])]


# Week 14 quarterfinals: Charlie beats Foxtrot, Delta beats Echo.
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


def _bracket(decided=False):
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


def _fake_get_bracket(decided=False):
    def _get(platform, league_id, bracket_type, season=None):
        return _bracket(decided) if bracket_type == "winners" else []
    return _get


def _league():
    return {"name": "Bracket Fixture League", "settings": dict(SETTINGS)}


def _deck_ctx():
    return {
        "platform": "sleeper", "season": 2026, "league_id": "BRACKET-L",
        "df_weekly": _df_weekly(), "roster_map": dict(NAMES),
        "matchups_by_week": _matchups_by_week(),
        "players_map": {}, "players_index": {},
        "league": _league(), "league_settings": dict(SETTINGS),
    }


def _quiet_deck(monkeypatch):
    monkeypatch.setattr(
        H, "_wrapped_weekly_player_leaders", lambda *a, **k: {})
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency", return_value={}), \
            mock.patch(
            "dashboard_services.recap_calculations.build_lineup_analysis",
            return_value={"available": False}):
        yield


@pytest.fixture
def quiet_deck(monkeypatch):
    yield from _quiet_deck(monkeypatch)


# ── the bracket renderer: decided games strike and advance ───────────────

def _desktop_rows(html):
    """Map team name -> its pb-trow class chunks in the desktop tree
    (a team can render twice: its own match row and the next-round
    slot it advanced into)."""
    desktop = html.split("pb-mtree")[0]
    rows = {}
    for chunk in desktop.split("<div class='pb-trow")[1:]:
        m = re.search(r"data-team-name='([^']+)'", chunk)
        if m:
            rows.setdefault(m.group(1), []).append(chunk[:60])
    return rows


def _render_bracket(decided):
    seed_map = {str(i): i for i in range(1, 9)}
    team_meta = {str(i): {"name": NAMES[i], "avatar": ""} for i in range(1, 9)}
    scores = {1: {"t1_score": 131.0, "t2_score": 103.0},
              2: {"t1_score": 127.0, "t2_score": 123.0}}
    return service.playoff_bracket(
        _bracket(decided), {str(i): NAMES[i] for i in range(1, 9)},
        {}, seed_map=seed_map, team_meta=team_meta, playoff_week_start=14,
        match_scores=scores if decided else {})


def test_decided_quarterfinal_strikes_loser_and_advances_winner():
    html = _render_bracket(decided=True)
    rows = _desktop_rows(html)
    assert any("--loser" in c for c in rows["Foxtrot"])
    assert any("--loser" in c for c in rows["Echo"])
    assert any("--winner" in c for c in rows["Charlie"])
    assert any("--winner" in c for c in rows["Delta"])
    # The winners occupy the semifinal slots: no Winner-of placeholders
    # remain for the decided games, and each winner renders twice
    # (quarterfinal row + semifinal row, in both trees).
    assert "Winner of Game 1" not in html
    assert "Winner of Game 2" not in html
    assert html.count("Charlie") >= 4
    assert html.count("Delta") >= 4
    # Decided-game scores render the way production shows them.
    assert "131.00" in html and "103.00" in html
    # The final is still open.
    assert "Winner of Semifinal 1" in html
    assert "Winner of Semifinal 2" in html


def test_undecided_bracket_keeps_winner_of_placeholders():
    html = _render_bracket(decided=False)
    assert "pb-trow--loser" not in html
    assert "Winner of Game 1" in html
    assert "Winner of Game 2" in html
    assert "Winner of Semifinal 1" in html
    rows = _desktop_rows(html)
    assert all("--winner" not in c for c in rows["Charlie"])


# ── Weekly Wrapped: final-week deck ──────────────────────────────────────

def _gotw_stub(ctx, week, platform, league_id, season):
    if week != 13:
        return None
    return {"team_a": "Delta", "team_b": "Echo", "roster_id_a": 4,
            "roster_id_b": 5, "rank_a": 4, "rank_b": 5,
            "record_a": "8-5", "record_b": "7-6", "win_prob_a": 55,
            "proj_a": 121.0, "proj_b": 116.0, "target_week": 14}


def test_final_week_deck_final_standings_then_bracket(quiet_deck, monkeypatch):
    monkeypatch.setattr(H, "get_bracket", _fake_get_bracket())
    monkeypatch.setattr(H, "_next_week_gotw_game", _gotw_stub)
    slides = H._build_weekly_wrapped_slides(
        _deck_ctx(), "Bracket Fixture League", 2026, 13)
    kinds = [s["kind"] for s in slides]
    assert kinds == ["cover", "headline", "scoreboard", "standings",
                     "bracket", "gotw", "ohmy"]

    standings = slides[3]
    assert standings["title"] == "Final standings"
    assert standings["eyebrow"] == "STANDINGS · FINAL"
    assert standings["lede"] == "6 playoff teams · Top 2 get a bye"
    assert standings["cut_after"] == 6
    rows = standings["rows"]
    assert [r["n"] for r in rows] == [NAMES[i] for i in range(1, 9)]
    assert all("out" not in str(r.get("cls") or "") for r in rows[:6])
    assert all("out" in str(r.get("cls") or "") for r in rows[6:])

    bracket = slides[4]
    assert bracket["title"] == "The bracket is set"
    html = bracket["bracket_html"]
    assert "pb-mtree" in html
    assert "Winner of Game 1" in html
    assert "Winner of Semifinal 1" in html
    # The mock drops the final's "side" sub-lines on the slide.
    assert " side</div>" not in html
    # ...but keeps the quarterfinal feeders' "#seed or #seed" sub-lines.
    assert "#4 Delta or #5 Echo" in html

    gotw = slides[5]
    assert gotw["stakes"] == [("Delta", "#4 seed · win or go home"),
                              ("Echo", "#5 seed · win or go home")]


def test_non_final_week_deck_is_unchanged(quiet_deck, monkeypatch):
    monkeypatch.setattr(H, "get_bracket", _fake_get_bracket())
    monkeypatch.setattr(H, "_next_week_gotw_game", _gotw_stub)
    slides = H._build_weekly_wrapped_slides(
        _deck_ctx(), "Bracket Fixture League", 2026, 12)
    kinds = [s["kind"] for s in slides]
    assert "bracket" not in kinds
    standings = next(s for s in slides if s["kind"] == "standings")
    assert standings["title"] == "Standings"
    assert [r["n"] for r in standings["rows"]] == [NAMES[i] for i in range(1, 6)]
    assert standings["cut_after"] == 0


# ── Weekly Recap: bracket-set week sections ──────────────────────────────

def _recap_ctx(with_playoffs=False):
    df = _df_weekly(with_playoffs)
    mbw = _matchups_by_week(with_playoffs)
    latest = 14 if with_playoffs else 13
    return {
        "platform": "sleeper", "season": 2026, "league_id": "BRACKET-L",
        "resolved_league_id": "BRACKET-L",
        "df_weekly": df, "roster_map": dict(NAMES), "users": [],
        "league": _league(), "league_settings": dict(SETTINGS),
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


def _recap_body(ctx, week, monkeypatch, decided=False):
    monkeypatch.setattr(H, "get_bracket", _fake_get_bracket(decided))
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency",
            return_value={"by_rid": {}, "state": "complete",
                          "completed_weeks": [], "incomplete": {}}):
        with app_module.app.test_request_context("/"):
            return recap_page.build_recap_body(ctx, selected_week=week,
                                               generic=True)


def test_recap_bracket_set_week_sections(monkeypatch):
    body = _recap_body(_recap_ctx(), 13, monkeypatch)
    assert "recap-playoff-picture" not in body
    assert "<h2>Playoff Picture</h2>" not in body
    assert "recap-playoff-bracket" in body
    assert "<h2>Playoff Bracket</h2>" in body
    # Mock board order (2026-12-23): standings live in the main column,
    # the story in the rail, and a set week's bracket below the board;
    # Up Next's slot sits in the main column ahead of both.
    order = [body.index("Standings &middot; After Week 13"),
             body.index("data-recap-upnext-slot"),
             body.index("Weekly Story"),
             body.index("Playoff Bracket")]
    assert order == sorted(order)

    # The bracket on the recap is production's render, sub-lines intact.
    bracket_seg = body.split("recap-playoff-bracket")[1].split("</section>")[0]
    assert "Winner of Semifinal 1" in bracket_seg
    assert "Alpha side" in bracket_seg

    # Power Rankings: the production Playoff line after the last field
    # team, and no eliminated strike on the non-field teams (Kaedon,
    # 2026-12-29 visual pass: the Standings page's power rankings carry
    # no strike, so the recap's pair reads one way; the line marks the
    # cut on its own).
    power_seg = body.split("Power Rankings &middot;")[1]
    assert "rc-power-out" not in power_seg
    last_field = max(power_seg.index(f'data-rid="{i}"') for i in range(1, 7))
    assert last_field < power_seg.index("pp-cut")
    assert "Playoff line" in power_seg


def test_recap_non_final_week_has_no_bracket_or_cut(monkeypatch):
    body = _recap_body(_recap_ctx(), 12, monkeypatch)
    assert "recap-playoff-bracket" not in body
    power_seg = body.split("Power Rankings &middot;")[1]
    assert "pp-cut" not in power_seg
    assert "rc-power-out" not in power_seg


def test_recap_playoff_week_bracket_shows_results(monkeypatch):
    body = _recap_body(_recap_ctx(with_playoffs=True), 14, monkeypatch,
                       decided=True)
    assert "recap-playoff-bracket" in body
    seg = body.split("recap-playoff-bracket")[1].split("</section>")[0]
    assert "pb-trow--loser" in seg
    assert "Winner of Game 1" not in seg
    assert seg.count("Charlie") >= 2  # quarterfinal row + semifinal slot
    assert "Winner of Semifinal 1" in seg


def _bracket_with_placement():
    """The fixture bracket plus Sleeper's placement games: the 5th
    Place game fed by the quarterfinal losers (round 2) and the 3rd
    Place game fed by the semifinal losers (round 3)."""
    return _bracket() + [
        {"r": 2, "m": 6, "t1": None, "t2": None, "t1_from": {"l": 1},
         "t2_from": {"l": 2}, "w": None, "l": None, "p": 5},
        {"r": 3, "m": 7, "t1": None, "t2": None, "t1_from": {"l": 3},
         "t2_from": {"l": 4}, "w": None, "l": None, "p": 3},
    ]


def test_recap_bracket_has_no_placement_games(monkeypatch):
    """Kaedon, 2026-12-15: lose the 3rd and 5th place stuff. The
    Recap's Playoff Bracket section renders the winners tree only --
    no placement strip -- even when the platform bracket carries
    placement games."""
    def _get(platform, league_id, bracket_type, season=None):
        return _bracket_with_placement() if bracket_type == "winners" else []
    monkeypatch.setattr(H, "get_bracket", _get)
    with mock.patch(
            "dashboard_services.season_efficiency."
            "compute_league_season_efficiency",
            return_value={"by_rid": {}, "state": "complete",
                          "completed_weeks": [], "incomplete": {}}):
        with app_module.app.test_request_context("/"):
            body = recap_page.build_recap_body(
                _recap_ctx(), selected_week=13, generic=True)
    assert "recap-playoff-bracket" in body
    seg = body.split("recap-playoff-bracket")[1].split("</section>")[0]
    assert "Winner of Semifinal 1" in seg
    assert "pb-places" not in seg
    assert "3rd Place" not in seg
    assert "5th Place" not in seg
    assert "Loser of Semifinal 1" not in seg


# ── multi-week rounds: spans, labels, and round-complete gating ──────────

TWO_WEEK_SETTINGS = {"playoff_week_start": 15, "playoff_teams": 6,
                     "playoff_round_type": 2}


def test_round_week_spans_from_settings():
    spans = service.playoff_round_week_spans(
        15, [1, 2, 3], {"playoff_round_type": 2})
    assert spans == {1: (15, 16), 2: (17, 18), 3: (19, 20)}
    # Sleeper round type 1: only the final runs two weeks.
    spans = service.playoff_round_week_spans(
        15, [1, 2, 3], {"playoff_round_type": 1})
    assert spans == {1: (15, 15), 2: (16, 16), 3: (17, 18)}
    # No round-length data in the settings: one-week rounds, the span
    # the bracket has always derived from playoff_week_start.
    spans = service.playoff_round_week_spans(15, [1, 2, 3], {})
    assert spans == {1: (15, 15), 2: (16, 16), 3: (17, 17)}
    assert service.playoff_round_week_spans(None, [1], {}) == {}


def _render_two_week(as_of_week):
    spans = service.playoff_round_week_spans(15, [1, 2, 3],
                                             TWO_WEEK_SETTINGS)
    return service.playoff_bracket(
        _bracket(decided=True), {str(i): NAMES[i] for i in range(1, 9)},
        {}, seed_map={str(i): i for i in range(1, 9)},
        team_meta={str(i): {"name": NAMES[i], "avatar": ""}
                   for i in range(1, 9)},
        playoff_week_start=15, round_weeks=spans, as_of_week=as_of_week)


def test_two_week_round_mid_round_no_strike_no_advance():
    html = _render_two_week(as_of_week=15)
    assert "Weeks 15-16" in html
    assert "pb-trow--loser" not in html
    assert "Winner of Game 1" in html
    assert "Winner of Game 2" in html


def test_two_week_round_complete_strikes_and_advances():
    html = _render_two_week(as_of_week=16)
    assert "Weeks 15-16" in html
    rows = _desktop_rows(html)
    assert any("--loser" in c for c in rows["Foxtrot"])
    assert any("--loser" in c for c in rows["Echo"])
    assert "Winner of Game 1" not in html
    assert html.count("Charlie") >= 4


def _two_week_ctx(through_week):
    rows = []

    def add(week, games):
        for mid, a, pa, b, pb in games:
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": week, "matchup_id": mid,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})

    for week in range(1, 15):
        add(week, _games(week))
    # Foxtrot leads Charlie after week 1 of Round 1; Charlie's week 2
    # wins the round on the two-week total (260.0 to 230.0).
    add(15, [(1, 3, 120.0, 6, 130.0), (2, 4, 125.0, 5, 110.0)])
    if through_week >= 16:
        add(16, [(1, 3, 140.0, 6, 100.0), (2, 4, 120.0, 5, 115.0)])
    return {
        "platform": "sleeper", "season": 2026, "league_id": "BRACKET-L",
        "resolved_league_id": "BRACKET-L",
        "df_weekly": pd.DataFrame(rows), "roster_map": dict(NAMES),
        "league": {"name": "Two Week League",
                   "settings": dict(TWO_WEEK_SETTINGS)},
        "league_settings": dict(TWO_WEEK_SETTINGS),
    }


def test_ctx_two_week_round_mid_round_and_complete(monkeypatch):
    monkeypatch.setattr(H, "get_bracket", _fake_get_bracket(decided=True))
    mid = H._ctx_playoff_bracket(_two_week_ctx(15))["html"]
    assert "Weeks 15-16" in mid
    assert "pb-trow--loser" not in mid
    assert "Winner of Game 1" in mid
    assert "130.00" in mid and "260.00" not in mid

    done = H._ctx_playoff_bracket(_two_week_ctx(16))["html"]
    assert "Weeks 15-16" in done
    assert "pb-trow--loser" in done
    assert "Winner of Game 1" not in done
    assert "260.00" in done  # the round total: both weeks summed


# ── AI story payload: the bracket-set facts replace the race ─────────────

def test_story_payload_carries_bracket_set_in_final_week():
    df = _df_weekly()
    payload = build_weekly_recap_payload(
        df, _matchups_by_week(), 13,
        {str(i): NAMES[i] for i in range(1, 9)}, _league())
    assert payload["playoff_race"] is None
    bracket_set = payload["bracket_set"]
    assert [s["team"] for s in bracket_set["seeds"]] == [
        NAMES[i] for i in range(1, 7)]
    assert bracket_set["seeds"][0]["record"] == "13-0"
    assert bracket_set["byes"] == ["Alpha", "Bravo"]
    assert bracket_set["first_round"] == [
        {"seed_a": 3, "team_a": "Charlie", "seed_b": 6, "team_b": "Foxtrot"},
        {"seed_a": 4, "team_a": "Delta", "seed_b": 5, "team_b": "Echo"},
    ]
    assert [t["team"] for t in bracket_set["first_two_out"]] == ["Golf", "Hotel"]


def test_story_payload_has_no_bracket_set_before_final_week():
    df = _df_weekly()
    payload = build_weekly_recap_payload(
        df, _matchups_by_week(), 12,
        {str(i): NAMES[i] for i in range(1, 9)}, _league())
    assert "bracket_set" not in payload
    assert payload["playoff_race"] is not None
