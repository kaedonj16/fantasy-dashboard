"""Season Wrapped expansion (2026-12): the league deck grows from 11 to
15 slides -- Season Timeline, Player Awards, Best Trade, Best Waiver
Claims Top 5, the expanded Hardware (6 plaques), Front Office plaques
on the Moves slide, and a History teaser gated on prior seasons. Your
Season stays a per-viewer extra outside the 15.

Fixture league: 4 teams, regular season Weeks 1-4, playoffs Weeks 5-6
(playoff_week_start=5, 2 playoff teams). Beta leads early, Alpha takes
the lead in Week 3 and wins the title. A Week 2 trade sends Pickup Pete
to Alpha for Alpha Wide; Wire Star is the season's top waiver claim.
"""
import pytest

pytest.importorskip("pandas")

import pandas as pd

from dashboard_services.pages import history_page as H


TEAMS = {1: "Alpha", 2: "Beta", 3: "Gamma", 4: "Delta"}

# (week, matchup_id, roster_id, points)
GAMES = [
    (1, 1, 2, 110.0), (1, 1, 1, 90.0),
    (1, 2, 3, 100.0), (1, 2, 4, 80.0),
    (2, 3, 1, 120.0), (2, 3, 3, 90.0),
    (2, 4, 2, 105.0), (2, 4, 4, 85.0),
    (3, 5, 1, 130.0), (3, 5, 2, 100.0),
    (3, 6, 3, 95.0), (3, 6, 4, 90.0),
    (4, 7, 1, 125.0), (4, 7, 3, 95.0),
    (4, 8, 2, 115.0), (4, 8, 4, 90.0),
    (5, 9, 1, 120.0), (5, 9, 2, 110.0),
    (6, 10, 1, 135.0), (6, 10, 2, 115.0),
]

# week -> roster_id -> {pid: points} (starters == players_points here)
BOX = {
    1: {1: {"pA1": 30.0, "pA2": 20.0}, 2: {"pB1": 25.0, "pP": 10.0},
        3: {"pG1": 22.0, "pS": 16.0, "pR": 9.0}, 4: {"pD1": 15.0, "pQ1": 5.0}},
    2: {1: {"pA1": 28.0, "pA2": 18.0, "pX": 15.0}, 2: {"pB1": 26.0, "pP": 12.0},
        3: {"pG1": 20.0, "pS": 17.0, "pR": 8.0}, 4: {"pD1": 12.0, "pQ1": 4.0}},
    3: {1: {"pA1": 25.0, "pP": 20.0, "pX": 18.0}, 2: {"pB1": 22.0, "pA2": 8.0},
        3: {"pG1": 20.0, "pS": 19.0, "pR": 7.0, "pY": 14.0, "pZ": 21.0},
        4: {"pD1": 12.0, "pQ1": 3.0}},
    4: {1: {"pA1": 27.0, "pP": 22.0, "pX": 20.0}, 2: {"pB1": 24.0, "pA2": 9.0},
        3: {"pG1": 18.0, "pS": 18.0, "pR": 6.0, "pY": 16.0, "pZ": 19.0},
        4: {"pD1": 10.0, "pQ1": 2.0}},
    5: {1: {"pA1": 26.0, "pP": 18.0, "pX": 17.0}, 2: {"pB1": 23.0, "pA2": 7.0},
        3: {"pY": 15.0}, 4: {}},
    6: {1: {"pA1": 29.0, "pP": 16.0, "pX": 19.0}, 2: {"pB1": 21.0, "pA2": 6.0},
        3: {"pY": 13.0}, 4: {}},
}

PLAYERS = {
    "pA1": {"name": "Alpha Back", "pos": "RB", "team": "SF"},
    "pA2": {"name": "Alpha Wide", "pos": "WR", "team": "SF"},
    "pB1": {"name": "Beta Arm", "pos": "QB", "team": "BUF"},
    "pP": {"name": "Pickup Pete", "pos": "WR", "team": "KC"},
    "pG1": {"name": "Gamma Back", "pos": "RB", "team": "DET"},
    "pD1": {"name": "Delta End", "pos": "TE", "team": "KC"},
    "pX": {"name": "Wire Star", "pos": "WR", "team": "KC"},
    "pY": {"name": "Wire Two", "pos": "RB", "team": "DET"},
    "pS": {"name": "Steal Sam", "pos": "WR", "team": "SF"},
    "pQ1": {"name": "Early Bust", "pos": "TE", "team": "BUF"},
    "pR": {"name": "Round Two", "pos": "RB", "team": "KC"},
    "pZ": {"name": "Dropped Dan", "pos": "WR", "team": "DET"},
}

DRAFT_PICKS = [
    {"player_id": "pA1", "roster_id": 1, "round": 1, "pick_no": 1},
    {"player_id": "pB1", "roster_id": 2, "round": 1, "pick_no": 2},
    {"player_id": "pG1", "roster_id": 3, "round": 1, "pick_no": 3},
    {"player_id": "pD1", "roster_id": 4, "round": 1, "pick_no": 4},
    {"player_id": "pA2", "roster_id": 1, "round": 2, "pick_no": 5},
    {"player_id": "pP", "roster_id": 2, "round": 2, "pick_no": 6},
    {"player_id": "pR", "roster_id": 3, "round": 2, "pick_no": 7},
    {"player_id": "pQ1", "roster_id": 4, "round": 2, "pick_no": 8},
    {"player_id": "pS", "roster_id": 3, "round": 6, "pick_no": 21},
]

PRIORS = [
    {"season": 2024, "champion": "Gamma", "highest_week_value": 150.0,
     "highest_week_team": "Gamma", "highest_week_week": 7},
    {"season": 2023, "champion": "Beta", "highest_week_value": 140.0,
     "highest_week_team": "Beta", "highest_week_week": 3},
]


def _df(games=GAMES):
    return pd.DataFrame([
        {"season": 2025, "week": wk, "matchup_id": mid, "roster_id": rid,
         "owner": TEAMS[rid], "points": pts, "finalized": True}
        for wk, mid, rid, pts in games
    ])


def _summary(**over):
    s = {
        "champion": "Alpha", "runner_up": "Beta",
        "champion_record": "3-1", "champion_manager": "",
        "highest_week_team": "Alpha", "highest_week_value": 135.0,
        "highest_week_week": 6,
        "closest_margin": 10.0,
        "closest_detail": {"winner": "Gamma", "loser": "Delta",
                           "winner_pts": 95.0, "loser_pts": 90.0, "week": 3},
        "biggest_blowout_margin": 30.0,
        "biggest_blowout_detail": {"winner": "Alpha", "loser": "Beta",
                                   "winner_pts": 130.0, "loser_pts": 100.0,
                                   "week": 3},
    }
    s.update(over)
    return s


def _pinfo(pid):
    p = PLAYERS[pid]
    return {"name": p["name"], "pos": p["pos"], "team": p["team"], "pid": pid}


def _ctx(priors=PRIORS, trade_assets=True):
    trade_teams = [
        {"rid": 1, "name": "Alpha",
         "gets": [_pinfo("pP")] if trade_assets else [],
         "sends": [_pinfo("pA2")] if trade_assets else []},
        {"rid": 2, "name": "Beta",
         "gets": [_pinfo("pA2")] if trade_assets else [],
         "sends": [_pinfo("pP")] if trade_assets else []},
    ]
    activity = pd.DataFrame([
        {"kind": "waiver", "week": 1, "ts": 1,
         "data": {"rid": 1, "name": "Alpha", "adds": [_pinfo("pX")]}},
        {"kind": "waiver", "week": 1, "ts": 2,
         "data": {"rid": 2, "name": "Beta", "adds": [_pinfo("pP")]}},
        {"kind": "waiver", "week": 2, "ts": 3,
         "data": {"rid": 3, "name": "Gamma", "adds": [_pinfo("pY")]}},
        {"kind": "waiver", "week": 2, "ts": 4,
         "data": {"rid": 4, "name": "Delta", "adds": [],
                  "drops": [_pinfo("pZ")]}},
        {"kind": "trade", "week": 2, "ts": 5,
         "data": {"teams": trade_teams}},
    ])
    ctx = {
        "platform": "sleeper", "resolved_league_id": "expansion-test-league",
        "season": 2025,
        "league": {"name": "Expansion League",
                   "settings": {"playoff_week_start": 5, "playoff_teams": 2}},
        "df_weekly": _df(),
        "roster_map": dict(TEAMS),
        "rosters": [{"roster_id": rid, "owner_id": f"u{rid}"} for rid in TEAMS],
        "users": [{"user_id": f"u{rid}", "username": f"mgr{rid}",
                   "display_name": f"Manager {rid}"} for rid in TEAMS],
        "players_map": dict(PLAYERS),
        "activity_df": activity,
    }
    if priors is not None:
        ctx["prior_season_summaries"] = list(priors)
    return ctx


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()

    def _fake_matchups(platform, league_id, week, season=None):
        return [{"roster_id": rid, "starters": list(pp.keys()),
                 "players_points": dict(pp)}
                for rid, pp in (BOX.get(int(week)) or {}).items()]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _fake_matchups)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: list(DRAFT_PICKS))
    monkeypatch.setattr(
        "dashboard_services.season_efficiency.compute_league_season_efficiency",
        lambda ctx: {"by_rid": {
            1: {"actual": 500.0, "optimal": 520.0, "eff": 96.2},
            2: {"actual": 400.0, "optimal": 460.0, "eff": 87.0},
        }})
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Alpha", 2.4), ("Gamma", -1.8)))
    yield
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()


def _slides(viewer=None, **ctx_kw):
    return H._build_wrapped_slides(_ctx(**ctx_kw), _summary(),
                                   "Expansion League", 2025, viewer=viewer)


def _kinds(slides):
    return [s["kind"] for s in slides]


def _by_kind(slides, kind):
    return next(s for s in slides if s["kind"] == kind)


VIEWER_BETA = {"user_id": "u2", "username": "mgr2", "roster_id": 2}

LEAGUE_ORDER = [
    "cover", "champion", "road", "timeline", "mvp", "playerawards",
    "records", "performers", "hardware", "besttrade", "waivers", "moves",
    "history", "finalstandings",
]


def test_fifteen_slide_league_deck_order():
    # 14 built league slides + the recap Share Card the renderer appends
    # = the 15-slide league deck. Your Season rides along per-viewer,
    # outside the count.
    slides = _slides(viewer=VIEWER_BETA)
    assert _kinds(slides) == (LEAGUE_ORDER[:12] + ["yourseason"]
                              + LEAGUE_ORDER[12:])
    assert len([k for k in _kinds(slides) if k != "yourseason"]) == 14
    assert _kinds(_slides()) == LEAGUE_ORDER
    recap = {"kind": "recap", "num": False, "big": "", "dp": 0,
             "suffix": "", "label": "", "sub": "", "eyebrow": "2025 RECAP",
             "recap": {}}
    html = H._wrapped_overlay_markup(slides + [recap], {}, 2025)
    assert html.rfind("data-kind='recap'") > html.rfind(
        "data-kind='finalstandings'")


def test_timeline_blocks_from_weekly_standings():
    tl = _by_kind(_slides(), "timeline")
    blocks = {b["k"]: b for b in tl["blocks"]}
    # Beta led Weeks 1-2, Alpha from Week 3: exactly one change.
    assert blocks["LEAD CHANGES"]["n"] == "1 lead changes"
    # Alpha won Weeks 2-6 straight (playoffs included in the streak run).
    assert blocks["LONGEST WIN STREAK"]["n"] == "Alpha"
    assert blocks["LONGEST WIN STREAK"]["value"] == "5 STRAIGHT WINS"
    # The eventual field {Alpha, Beta} first held from Week 2 on
    # (Beta 2-0, Alpha ahead of Gamma on points for the second spot).
    assert blocks["PLAYOFF FIELD LOCKED"]["n"] == "Week 2"


def test_best_trade_arithmetic():
    bt = H._wrapped_best_trade(_ctx())
    # Week 2 trade: Alpha received Pickup Pete (20+22+18+16 = 76.0 starter
    # points after the trade) and sent Alpha Wide (8+9+7+6 = 30.0).
    assert bt["team"] == "Alpha"
    assert bt["partner"] == "Beta"
    assert bt["week"] == 2
    assert bt["got_pts"] == 76.0
    assert bt["gave_pts"] == 30.0
    assert bt["net"] == 46.0
    assert [p["name"] for p in bt["got"]] == ["Pickup Pete"]
    assert [p["name"] for p in bt["gave"]] == ["Alpha Wide"]
    slide = _by_kind(_slides(), "besttrade")
    assert slide["trade"]["net"] == 46.0
    html = H._wrapped_overlay_markup(
        _slides() + [{"kind": "cover", "eyebrow": "X", "num": False,
                      "big": "Pad", "dp": 0, "suffix": "", "label": "",
                      "sub": ""}] * 2, {}, 2025)
    assert "data-kind='besttrade'" in html
    # Mock layout: the winning team is the slide's huge line.
    assert "tw-huge-sm'>Alpha</h2>" in html


def test_best_trade_gated_without_player_assets():
    # A trade row with no gets/sends (picks-only / unrecorded assets)
    # cannot be scored: no slide, no fleecing plaque.
    slides = _slides(trade_assets=False)
    assert "besttrade" not in _kinds(slides)
    moves = _by_kind(slides, "moves")
    awards = [p["award"] for p in moves.get("plaques") or []]
    assert "BIGGEST FLEECING" not in awards


def test_waiver_claims_ranked_by_post_claim_starter_points():
    claims = H._wrapped_waiver_claims(_ctx())
    # Wire Star: 15+18+20+17+19 = 89 over 5 starts for Alpha after the
    # Week 1 claim. Wire Two: 58 over 4 starts for Gamma. Pickup Pete
    # only banked his Week 2 start (12) for Beta before being traded.
    assert [(c["name"], c["pts"], c["starts"]) for c in claims] == [
        ("Wire Star", 89.0, 5), ("Wire Two", 58.0, 4),
        ("Pickup Pete", 12.0, 1)]
    assert claims[0]["team"] == "Alpha" and claims[0]["week"] == 1
    assert claims[0]["faab"] is None  # no bid in the activity data
    slide = _by_kind(_slides(), "waivers")
    assert slide["rows"][0][1] == "Wire Star"
    assert slide["rows"][0][4] is True  # gold top row, performer geometry
    assert "claimed Week 1" in slide["rows"][0][0]


def test_player_awards_plaques():
    pa = _by_kind(_slides(), "playerawards")
    # Mr Consistent needs 8+ scored weeks; this 6-week fixture gates it
    # off honestly instead of crowning a tiny sample.
    assert [p["award"] for p in pa["plaques"]] == [
        "BREAKOUT", "BIGGEST BUST", "BOOM KING"]
    by_award = {p["award"]: p for p in pa["plaques"]}
    # Steal Sam: round-6 pick, 70.0 starter points.
    assert by_award["BREAKOUT"]["team"] == "Steal Sam"
    assert by_award["BREAKOUT"]["stat"] == "70.0"
    # Early Bust: round-2 pick, 14.0 points (early-round median is 80).
    assert by_award["BIGGEST BUST"]["team"] == "Early Bust"
    assert by_award["BIGGEST BUST"]["stat"] == "14.0"
    # Alpha Back cleared the 25-point RB bar in all six weeks.
    assert by_award["BOOM KING"]["team"] == "Alpha Back"
    assert by_award["BOOM KING"]["stat"] == "6×"


def test_player_awards_consistency_and_boom_thresholds(monkeypatch):
    box = {}
    for wk in range(1, 11):
        box[wk] = {
            1: {"pC": 20.0},
            2: {"pBoom": 35.0 if wk <= 4 else 5.0},
        }
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups",
        lambda platform, league_id, week, season=None: [
            {"roster_id": rid, "starters": list(pp.keys()),
             "players_points": dict(pp)}
            for rid, pp in (box.get(int(week)) or {}).items()])
    ctx = _ctx()
    ctx["resolved_league_id"] = "awards-unit-league"
    # The boxscore sweep bounds itself by the df's last week, so the
    # fixture df has to span the same 10 weeks as the box scores.
    ctx["df_weekly"] = pd.DataFrame([
        {"season": 2025, "week": wk, "matchup_id": 1, "roster_id": rid,
         "owner": TEAMS[rid], "points": 100.0, "finalized": True}
        for wk in range(1, 11) for rid in (1, 2)])
    ctx["players_map"] = {
        "pC": {"name": "Steady Ed", "pos": "RB", "team": "SF"},
        "pBoom": {"name": "Boom Brad", "pos": "WR", "team": "KC"},
    }
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()
    plaques = H._wrapped_player_awards(ctx, {})
    by_award = {p["award"]: p for p in plaques}
    assert by_award["MR CONSISTENT"]["team"] == "Steady Ed"
    assert by_award["MR CONSISTENT"]["stat"] == "±0.0"
    assert by_award["BOOM KING"]["team"] == "Boom Brad"
    assert by_award["BOOM KING"]["stat"] == "4×"


def test_front_office_plaques_on_moves_slide():
    moves = _by_kind(_slides(), "moves")
    by_award = {p["award"]: p for p in moves["plaques"]}
    assert set(by_award) == {"DRAFT STEAL", "WAIVER KING",
                             "ONE THAT GOT AWAY", "BIGGEST FLEECING"}
    assert by_award["DRAFT STEAL"]["team"] == "Steal Sam"
    assert by_award["DRAFT STEAL"]["stat"] == "70.0"
    assert by_award["WAIVER KING"]["team"] == "Alpha"
    assert by_award["WAIVER KING"]["stat"] == "89.0"
    # Dropped Dan scored 21 + 19 = 40 for Gamma after Delta's Week 2 drop.
    assert by_award["ONE THAT GOT AWAY"]["team"] == "Dropped Dan"
    assert by_award["ONE THAT GOT AWAY"]["stat"] == "40.0"
    assert by_award["BIGGEST FLEECING"]["team"] == "Alpha"
    assert by_award["BIGGEST FLEECING"]["stat"] == "+46.0"
    # The original Best Move verdict still rides the same slide.
    assert moves["bestmove"]["name"] == "Wire Star"
    assert moves["bestmove"]["pts"] == 89.0


def test_hardware_expansion_values():
    hw = _by_kind(_slides(), "hardware")
    by_award = {p["award"]: p for p in hw["plaques"]}
    assert [p["award"] for p in hw["plaques"]] == [
        "BEST COACH", "LUCKIEST", "UNLUCKIEST",
        "MOST CONSISTENT", "TOUGHEST SCHEDULE", "STEAMROLLER"]
    # Gamma's weekly totals (100, 90, 95, 95) swing least: ±4.1.
    assert by_award["MOST CONSISTENT"]["team"] == "Gamma"
    assert by_award["MOST CONSISTENT"]["stat"] == "±4.1"
    # Gamma faced 415 points, joint-most and first in standings order.
    assert by_award["TOUGHEST SCHEDULE"]["team"] == "Gamma"
    assert by_award["TOUGHEST SCHEDULE"]["stat"] == "415"
    # Alpha outscored opponents 465-395 over 4 games: +17.5 a game.
    assert by_award["STEAMROLLER"]["team"] == "Alpha"
    assert by_award["STEAMROLLER"]["stat"] == "+17.5"


def test_history_teaser_from_prior_seasons():
    hist = _by_kind(_slides(), "history")
    blocks = {b["k"]: b for b in hist["blocks"]}
    assert blocks["SEASONS IN THE BOOKS"]["n"] == "3 seasons"
    assert blocks["ALL-TIME RECORD"]["n"] == "Gamma"
    assert blocks["ALL-TIME RECORD"]["value"] == "150.0 PTS"
    assert hist["broken"] is False  # this season's 135 did not break it


def test_history_teaser_broken_badge_and_gating():
    ctx = _ctx()
    slides = H._build_wrapped_slides(
        ctx, _summary(highest_week_value=160.0), "Expansion League", 2025)
    hist = _by_kind(slides, "history")
    assert hist["broken"] is True
    assert hist["blocks"][-1]["n"] == "Alpha"
    html = H._wrapped_overlay_markup(
        slides + [{"kind": "cover", "eyebrow": "X", "num": False,
                   "big": "Pad", "dp": 0, "suffix": "", "label": "",
                   "sub": ""}] * 2, {}, 2025)
    assert "BROKEN THIS SEASON" in html
    # No prior seasons on record: the slide omits entirely.
    assert "history" not in _kinds(_slides(priors=None))
    assert "history" not in _kinds(_slides(priors=[]))
