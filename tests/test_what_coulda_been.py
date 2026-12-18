"""What Coulda Been (Personal Wrapped, 2026-12): the gated what-if
slides. Weekly Personal gains The One Swap (a single swap that flips a
loss); Season Personal gains Perfect Coach Record, Pick Right After
Yours, The Drop That Beat You, and Trade You'd Undo (multi-player
packages only). Every finder gates hard: no candidate clearing the
bar, no slide.

Fixture league: 4 teams, regular season Weeks 1-4, playoffs Week 5.
Alpha goes 1-3 with the league's best optimal lineups (4-0, top seed),
drafted Weak Pick one pick before Next Star, dropped Dropped Dan in
Week 1 (claimed by Gamma in Week 2, who then beat Alpha with him
starting), and lost a Week 2 2-for-2 trade by 82 post-trade points.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from dashboard_services.pages import history_page as H  # noqa: E402


TEAMS = {1: "Alpha", 2: "Beta", 3: "Gamma", 4: "Delta"}

# (week, matchup_id, roster_id, points): Alpha 1-3, Beta 3-1,
# Gamma 4-0, Delta 0-4 in the regular season.
GAMES = [
    (1, 1, 1, 90.0), (1, 1, 2, 100.0),
    (1, 2, 3, 95.0), (1, 2, 4, 85.0),
    (2, 3, 1, 92.0), (2, 3, 3, 100.0),
    (2, 4, 2, 98.0), (2, 4, 4, 88.0),
    (3, 5, 1, 105.0), (3, 5, 4, 95.0),
    (3, 6, 2, 100.0), (3, 6, 3, 102.0),
    (4, 7, 1, 96.0), (4, 7, 2, 104.0),
    (4, 8, 3, 99.0), (4, 8, 4, 90.0),
]

# week -> roster_id -> {pid: starter points}
BOX = {
    1: {1: {"pMine": 5.0, "pAWR": 20.0},
        2: {"pNext": 30.0, "pB2": 15.0},
        3: {"pG1": 22.0}, 4: {"pD1": 15.0}},
    2: {1: {"pMine": 6.0, "pAWR": 18.0},
        2: {"pNext": 32.0},
        3: {"pG1": 20.0, "pDrop": 25.0}, 4: {"pD1": 12.0}},
    3: {1: {"pMine": 5.0, "pAWR": 22.0, "pT1": 6.0, "pT2": 4.0},
        2: {"pNext": 31.0, "pS1": 28.0, "pS2": 20.0},
        3: {"pG1": 20.0, "pDrop": 27.0}, 4: {"pD1": 12.0}},
    4: {1: {"pMine": 6.0, "pAWR": 19.0, "pT1": 5.0, "pT2": 3.0},
        2: {"pNext": 33.0, "pS1": 30.0, "pS2": 22.0},
        3: {"pG1": 18.0, "pDrop": 26.0}, 4: {"pD1": 10.0}},
}

PLAYERS = {
    "pMine": {"name": "Weak Pick", "pos": "RB", "team": "SF"},
    "pNext": {"name": "Next Star", "pos": "RB", "team": "KC"},
    "pAWR": {"name": "Alpha Wide", "pos": "WR", "team": "SF"},
    "pB2": {"name": "Beta Two", "pos": "WR", "team": "BUF"},
    "pG1": {"name": "Gamma Back", "pos": "RB", "team": "DET"},
    "pD1": {"name": "Delta End", "pos": "TE", "team": "KC"},
    "pDrop": {"name": "Dropped Dan", "pos": "WR", "team": "DET"},
    "pS1": {"name": "Sent Star", "pos": "RB", "team": "KC"},
    "pS2": {"name": "Sent Gem", "pos": "WR", "team": "KC"},
    "pT1": {"name": "Trade Dud", "pos": "RB", "team": "BUF"},
    "pT2": {"name": "Trade Dud Two", "pos": "WR", "team": "BUF"},
    "pX1": {"name": "Extra One", "pos": "QB", "team": "BUF"},
    "pX2": {"name": "Extra Two", "pos": "QB", "team": "DET"},
}

DRAFT_PICKS = [
    {"player_id": "pMine", "roster_id": 1, "round": 1, "pick_no": 1},
    {"player_id": "pNext", "roster_id": 2, "round": 1, "pick_no": 2},
    {"player_id": "pG1", "roster_id": 3, "round": 1, "pick_no": 3},
    {"player_id": "pD1", "roster_id": 4, "round": 1, "pick_no": 4},
    {"player_id": "pAWR", "roster_id": 1, "round": 2, "pick_no": 5},
    {"player_id": "pB2", "roster_id": 2, "round": 2, "pick_no": 6},
    {"player_id": "pX1", "roster_id": 3, "round": 2, "pick_no": 7},
    {"player_id": "pX2", "roster_id": 4, "round": 2, "pick_no": 8},
]

# Per-week (actual, optimal) by roster: Alpha's optimal wins every
# week; nobody else's optimal beats Alpha's in their meetings.
_EFF_WEEKS = {
    1: [(90.0, 115.0), (92.0, 118.0), (105.0, 110.0), (96.0, 120.0)],
    2: [(100.0, 102.0), (98.0, 105.0), (100.0, 101.0), (104.0, 106.0)],
    3: [(95.0, 100.0), (100.0, 103.0), (102.0, 104.0), (99.0, 101.0)],
    4: [(85.0, 90.0), (88.0, 92.0), (95.0, 97.0), (90.0, 93.0)],
}


def _eff(weeks_by_rid=None):
    src = weeks_by_rid or _EFF_WEEKS
    return {"by_rid": {
        rid: {"actual": sum(a for a, _ in wk), "optimal": sum(o for _, o in wk),
              "eff": 80.0,
              "weeks": [{"week": i + 1, "actual": a, "optimal": o}
                        for i, (a, o) in enumerate(wk)]}
        for rid, wk in src.items()}}


def _pinfo(pid):
    p = PLAYERS[pid]
    return {"name": p["name"], "pos": p["pos"], "team": p["team"], "pid": pid}


def _df(games=GAMES):
    return pd.DataFrame([
        {"season": 2025, "week": wk, "matchup_id": mid, "roster_id": rid,
         "owner": TEAMS[rid], "points": pts, "finalized": True}
        for wk, mid, rid, pts in games
    ])


def _summary():
    return {"champion": "Gamma", "runner_up": "Beta",
            "champion_record": "4-0", "champion_manager": "",
            "highest_week_team": "Alpha", "highest_week_value": 105.0,
            "highest_week_week": 3, "closest_margin": 2.0,
            "closest_detail": None, "biggest_blowout_margin": 10.0,
            "biggest_blowout_detail": None}


def _ctx(trade=True, drops=True):
    rows = [
        {"kind": "waiver", "week": 2, "ts": 3,
         "data": {"rid": 3, "name": "Gamma", "adds": [_pinfo("pDrop")]}},
    ]
    if drops:
        rows.insert(0, {"kind": "waiver", "week": 1, "ts": 1,
                        "data": {"rid": 1, "name": "Alpha", "adds": [],
                                 "drops": [_pinfo("pDrop")]}})
    if trade:
        rows.append({
            "kind": "trade", "week": 2, "ts": 5,
            "data": {"teams": [
                {"rid": 1, "name": "Alpha",
                 "gets": [_pinfo("pT1"), _pinfo("pT2")],
                 "sends": [_pinfo("pS1"), _pinfo("pS2")]},
                {"rid": 2, "name": "Beta",
                 "gets": [_pinfo("pS1"), _pinfo("pS2")],
                 "sends": [_pinfo("pT1"), _pinfo("pT2")]},
            ]}})
    return {
        "platform": "sleeper", "resolved_league_id": "coulda-test-league",
        "season": 2025,
        "league": {"name": "Coulda League",
                   "settings": {"playoff_week_start": 5, "playoff_teams": 2}},
        "df_weekly": _df(),
        "roster_map": dict(TEAMS),
        "rosters": [{"roster_id": rid, "owner_id": f"u{rid}"} for rid in TEAMS],
        "users": [{"user_id": f"u{rid}", "username": f"mgr{rid}",
                   "display_name": f"Manager {rid}"} for rid in TEAMS],
        "players_map": dict(PLAYERS),
        "activity_df": pd.DataFrame(rows),
    }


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
        lambda ctx: _eff())
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Gamma", 1.2), ("Delta", -1.5)))
    yield
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()


def _personal(team="Alpha", rid=1, **ctx_kw):
    return H._build_season_personal_slides(
        _ctx(**ctx_kw), _summary(), "Coulda League", 2025, team, rid)


def _by_kind(slides, kind):
    return next(s for s in slides if s["kind"] == kind)


# ── Season Personal: all four slides fire, in order ──────────────────

def test_season_personal_coulda_slides_fire_in_order():
    slides = _personal()
    kinds = [s["kind"] for s in slides]
    for kind in ("coulda_coach", "coulda_pick", "coulda_drop",
                 "coulda_trade"):
        assert kind in kinds
    assert (kinds.index("coulda_coach") < kinds.index("coulda_pick")
            < kinds.index("coulda_drop") < kinds.index("coulda_trade")
            < kinds.index("pstanding"))


def test_perfect_coach_record_values():
    coach = _by_kind(_personal(), "coulda_coach")
    assert "4-0" in coach["title"]
    boxes = {b["label"]: b["num"] for b in coach["boxes"]}
    assert boxes["Actual · No. 3 seed"] == "1-3"
    assert boxes["Optimal · No. 1 seed"] == "4-0"
    assert boxes["Points left on the bench"] == "80.0"
    # The biggest single miss is one proof line, not a second swap slide.
    miss = [b for b in coach["blocks"] if b["k"] == "BIGGEST MISS"]
    assert len(miss) == 1 and miss[0]["n"] == "Week 2"


def test_perfect_coach_gates_off_without_a_better_fate(monkeypatch):
    flat = {rid: [(a, a + 1.0) for a, _ in wk]
            for rid, wk in _EFF_WEEKS.items()}
    monkeypatch.setattr(
        "dashboard_services.season_efficiency.compute_league_season_efficiency",
        lambda ctx: _eff(flat))
    coach = H._coulda_perfect_coach(
        _ctx(), "Alpha", 1, H._wrapped_all_games(_df()))
    assert coach is None


def test_next_pick_slide_values():
    pick = _by_kind(_personal(), "coulda_pick")
    assert pick["blocks"][0]["n"] == "Weak Pick"
    assert pick["blocks"][1]["n"] == "Next Star"
    # Next Star 126.0 season points, Weak Pick 22.0: a 104.0 gap.
    assert "104.0" in pick["title"]
    boxes = {b["label"]: b["num"] for b in pick["boxes"]}
    assert boxes["Your pick finished"] == "RB4"
    assert boxes["The next pick finished"] == "RB1"


def test_next_pick_gates_off_below_the_bar(monkeypatch):
    picks = [dict(p) for p in DRAFT_PICKS]
    for p in picks:
        if p["player_id"] == "pNext":
            p["pick_no"] = 3
        elif p["player_id"] == "pG1":
            p["pick_no"] = 2
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: picks)
    # Alpha's first pick is now followed by Gamma Back (80.0 vs 22.0 is
    # still a gap, so follow Alpha's second pick instead): Alpha Wide
    # (79.0) is followed by Beta Two (15.0), and Weak Pick's pair is
    # checked on its own below.
    res = H._coulda_next_pick(_ctx(), 1)
    assert res is not None and res["next"]["name"] == "Gamma Back"
    # A league where the next pick scored less: Delta's pick is last in
    # round 1 order here, so give Delta Alpha's slot shape instead.
    res_delta = H._coulda_next_pick(_ctx(), 4)
    assert res_delta is None


def test_drop_slide_values_and_timeline():
    drop = _by_kind(_personal(), "coulda_drop")
    assert "THEN HE BEAT YOU" in drop["title"]
    assert "TE3" not in drop["title"] and "WR1" in drop["title"]
    blocks = {b["k"]: b for b in drop["blocks"]}
    assert blocks["DROPPED"]["n"] == "Week 1"
    assert blocks["CLAIMED"]["n"] == "Week 2"
    assert "Gamma" in blocks["CLAIMED"]["note"]
    assert blocks["AFTER THE DROP"]["value"] == "78.0 PTS"
    assert "25.0" in blocks["THE REMATCH"]["note"]


def test_drop_gates_off_when_activity_has_no_drops():
    assert H._coulda_drop(_ctx(drops=False), "Alpha", 1) is None
    kinds = [s["kind"] for s in _personal(drops=False)]
    assert "coulda_drop" not in kinds


def test_trade_undo_is_a_multi_player_package():
    trade = _by_kind(_personal(), "coulda_trade")
    deals = {d["label"]: d["entries"] for d in trade["deals"]}
    sent = deals["SENT TO Beta"]
    got = deals["GOT BACK"]
    assert [e["name"] for e in sent] == ["Sent Star", "Sent Gem"]
    assert [e["name"] for e in got] == ["Trade Dud", "Trade Dud Two"]
    # Post-trade starter points and PPG travel with every player.
    assert sent[0]["pts"] == 58.0 and sent[0]["ppg"] == 29.0
    assert got[0]["pts"] == 11.0 and got[0]["ppg"] == 5.5
    boxes = {b["label"]: b["num"] for b in trade["boxes"]}
    assert boxes["Points you sent"] == "100.0"
    assert boxes["Points back"] == "18.0"
    assert boxes["Point gap"] == "82.0"


def test_trade_undo_gates(monkeypatch):
    base = {"team": "Alpha", "rid": "1", "week": 2, "partner": "Beta",
            "got_pts": 18.0, "gave_pts": 100.0, "net": -82.0}

    def _cand(got, gave, net):
        c = dict(base)
        c["got"] = [{"pid": f"g{i}", "name": f"G{i}", "pos": "RB",
                     "pts": 9.0} for i in range(got)]
        c["gave"] = [{"pid": f"s{i}", "name": f"S{i}", "pos": "RB",
                      "pts": 50.0} for i in range(gave)]
        c["net"] = net
        return c

    # 1-for-1 is never a package, however bad it was.
    monkeypatch.setattr(H, "_wrapped_all_trades",
                        lambda ctx: [_cand(1, 1, -82.0)])
    assert H._coulda_trade_undo(_ctx(), "Alpha", 1) is None
    # A multi-player deal under the materiality bar stays off.
    monkeypatch.setattr(H, "_wrapped_all_trades",
                        lambda ctx: [_cand(2, 2, -30.0)])
    assert H._coulda_trade_undo(_ctx(), "Alpha", 1) is None
    # A 2-for-1 package over the bar qualifies.
    monkeypatch.setattr(H, "_wrapped_all_trades",
                        lambda ctx: [_cand(1, 2, -82.0)])
    res = H._coulda_trade_undo(_ctx(), "Alpha", 1)
    assert res is not None and res["gap"] == 82.0


# ── Weekly Personal: The One Swap ────────────────────────────────────

def _swap_matchups():
    def _side(rid, name, starters, bench):
        return {"roster_id": rid, "name": name, "username": name,
                "lineup_is_historical": True,
                "starters": starters, "bench": bench}
    return {3: [{
        "left": _side("1", "Alpha",
                      [{"pid": "s1", "name": "Starter Sam", "pos": "RB",
                        "pts": 6.0}],
                      [{"pid": "b1", "name": "Bench Star", "pos": "RB",
                        "pts": 28.4}]),
        "right": _side("2", "Beta",
                       [{"pid": "s2", "name": "Beta Back", "pos": "RB",
                         "pts": 24.0}],
                       []),
    }]}


def test_weekly_swap_finder_flips_a_loss():
    ctx = {"matchups_by_week": _swap_matchups(), "roster_positions": []}
    swap = H._coulda_weekly_swap(ctx, "Alpha", 1, 3, 110.2, 128.1)
    assert swap is not None
    assert swap["bench_name"] == "Bench Star"
    assert swap["starter_name"] == "Starter Sam"
    assert swap["gap"] == 22.4
    assert swap["new_pts"] == 132.6
    assert swap["margin"] == 4.5
    assert swap["bench_rank"] == 1


def test_weekly_swap_gates():
    ctx = {"matchups_by_week": _swap_matchups(), "roster_positions": []}
    # Already won: no slide.
    assert H._coulda_weekly_swap(ctx, "Alpha", 1, 3, 130.0, 128.1) is None
    # Swap helps but does not flip the result: no slide.
    assert H._coulda_weekly_swap(ctx, "Alpha", 1, 3, 100.0, 128.1) is None
    # No historical lineup data: no slide.
    assert H._coulda_weekly_swap({}, "Alpha", 1, 3, 110.2, 128.1) is None


def test_weekly_swap_rejects_multi_move_rotations(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.recap_calculations.build_lineup_analysis",
        lambda mbw, wk, roster_positions=None: {
            "available": True, "teams": [],
            "missed_opportunities": [{
                "team": "Alpha", "gap": 30.0,
                "starter": {"name": "Starter Sam", "pts": 6.0},
                "bench_player": {"name": "Bench Star", "pos": "RB",
                                 "pts": 28.4},
                "rotation_in": [{"name": "A"}, {"name": "B"}],
                "rotation_out": [{"name": "C"}, {"name": "D"}]}]})
    ctx = {"matchups_by_week": {}, "roster_positions": []}
    assert H._coulda_weekly_swap(ctx, "Alpha", 1, 3, 110.2, 128.1) is None


def test_personal_weekly_deck_carries_the_swap_slide():
    df = pd.DataFrame([
        {"week": 3, "owner": "Alpha", "points": 110.2,
         "points_against": 128.1, "matchup_id": 1, "finalized": True,
         "roster_id": 1},
        {"week": 3, "owner": "Beta", "points": 128.1,
         "points_against": 110.2, "matchup_id": 1, "finalized": True,
         "roster_id": 2},
        {"week": 3, "owner": "Gamma", "points": 100.0,
         "points_against": 95.0, "matchup_id": 2, "finalized": True,
         "roster_id": 3},
        {"week": 3, "owner": "Delta", "points": 95.0,
         "points_against": 100.0, "matchup_id": 2, "finalized": True,
         "roster_id": 4},
    ])
    ctx = {
        "platform": "sleeper", "league_id": "L1",
        "resolved_league_id": "L1", "season": 2025,
        "league": {"name": "Coulda League"}, "df_weekly": df,
        "roster_map": dict(TEAMS),
        "players_map": dict(PLAYERS),
        "matchups_by_week": _swap_matchups(), "roster_positions": [],
    }
    slides = H._build_weekly_personal_slides(ctx, "Coulda League", 2025, 3,
                                             "Alpha", 1)
    swap = _by_kind(slides, "coulda_swap")
    assert "BENCH STAR" in swap["title"]
    assert "WIN BY 4.5" in swap["title"]
    # Static slide: no toggle/action payload rides the slide dict.
    assert not any(k in swap for k in ("toggle", "action", "button"))


def test_coulda_slides_render_in_the_timo_deck():
    slides = _personal()
    html = H._wrapped_overlay_markup(
        slides, share_data={"league": "Coulda League"}, season=2025,
        scope="personal", team="Alpha")
    assert "WHAT COULDA BEEN" in html
    assert "ONE PICK LATER" in html
    assert "THE TRADE YOU&#x27;D UNDO" in html  # apostrophe is HTML-escaped
    assert "border-radius: 999px" not in html
    assert "—" not in html.split("WHAT COULDA BEEN")[1][:2000]
