"""Scout tab smoke tests: weekly opponent scouting report.

Does not import Flask. Matchups may use the live hub shape (left/right) or the
older team1/team2 shape. The report is a gameplan card (verdict, derived plan
rows, always-open "Positional Edge") plus an opponent threat card ("Their
threats") with soft spots.
"""
from __future__ import annotations

from dashboard_services.pages.scout_page import build_scout_body


def test_scout_unsigned_in_prompt():
    html = build_scout_body({"viewer": {}})
    assert "Sign in to view your scouting report" in html
    assert "Sleeper username" in html


def test_scout_unsigned_in_espn_hint():
    html = build_scout_body({"viewer": {}, "platform": "espn"})
    assert "ESPN team name" in html


def test_scout_unsigned_in_yahoo_and_mfl_hints():
    yahoo = build_scout_body({"viewer": {}, "platform": "yahoo"})
    mfl = build_scout_body({"viewer": {}, "platform": "mfl"})
    assert "Yahoo team name" in yahoo
    assert "MFL team name" in mfl
    assert "Sleeper username" not in yahoo
    assert "Sleeper username" not in mfl


def test_scout_offseason_message():
    html = build_scout_body({"viewer": {"viewer_roster_id": "1"}, "offseason_mode": True})
    assert "regular season" in html


def _ctx(matchups):
    return {
        "viewer": {"viewer_roster_id": "1"},
        "platform": "sleeper",
        "league_id": "L1",
        "season": 2026,
        "current_week": 3,
        "offseason_mode": False,
        "rosters": [
            {"roster_id": 1, "players": ["111"], "starters": ["111"]},
            {"roster_id": 2, "players": ["222"], "starters": ["222"]},
        ],
        "roster_map": {"1": "You", "2": "Rival FC"},
        "standings_map": {
            "2": {"wins": 3, "losses": 1, "pf": 412.4, "pa": 355.1},
        },
        "players_index": {
            "111": {"name": "You Star", "pos": "QB", "team": "BUF"},
            "222": {"name": "Rival Star", "pos": "WR", "team": "KC"},
        },
        "matchups_by_week": {3: matchups},
        "statuses": {3: {"statuses": {}}},
        "proj_by_roster": {(3, "2"): 118.4},
        "proj_by_week": {3: {"111": 21.0, "222": 18.4}},
        # Inject empty weekly-score maps so tests never read the stat-file cache
        # from disk. Boom/bust tests below override prior_pts_map with real data.
        "weekly_pts_map": {},
        "prior_pts_map": {},
        "prior_season": None,
    }


def test_scout_renders_from_live_left_right_matchups():
    html = build_scout_body(_ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}], "pts_total": None},
        }
    ]))
    assert "No matchup found" not in html
    assert "Rival Star" in html          # opponent starter, name resolved
    assert "18.4 proj" in html           # their projection chip
    assert "scout-ppg" in html
    assert "Rival FC" in html            # opponent team name
    assert "Sleeper proj" in html
    assert "Positional Edge" in html
    assert "Their threats" in html
    # Gameplan layout: verdict line up top, no accordion sections anymore.
    assert "scout-verdict" in html
    assert "You are favored by" in html
    assert "<details" not in html


def test_scout_falls_back_to_team1_team2():
    html = build_scout_body(_ctx([
        {
            "team1": {"roster_id": 1, "starters": ["111"]},
            "team2": {"roster_id": 2, "starters": ["222"], "pts_total": None},
        }
    ]))
    assert "Rival Star" in html
    assert "18.4 proj" in html


def test_scout_positional_edge_flags_underdog():
    # You: QB 21.0. Them: WR 18.4. You lead overall, so "You favored".
    html = build_scout_body(_ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}]},
        }
    ]))
    assert "You are favored by" in html
    # The margin appears once: no favored-by pill repeating it in the
    # Positional Edge head, and no page-head dual title above the card
    # (the hub tab already says Scout).
    assert "You favored by" not in html
    assert "page-head" not in html
    assert "<h1" not in html
    # Their QB slot is empty: the gameplan call says so instead of
    # trailing off at a dangling "vs".
    assert "an empty QB slot" in html


def test_scout_missing_proj_is_labeled():
    ctx = _ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}]},
        }
    ])
    ctx["proj_by_week"] = {3: {}}
    html = build_scout_body(ctx)
    assert "Proj unavailable" in html
    # No weekly projections at all -> edge section explains why, no crash.
    assert "projections aren't available" in html


def test_scout_injury_note_surfaces_out_starter():
    ctx = _ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}]},
        }
    ])
    ctx["statuses"] = {3: {"statuses": {"222": "O"}}}
    html = build_scout_body(ctx)
    assert "may not play" in html
    assert "inj-o" in html


def test_scout_no_matchup_found():
    ctx = _ctx([
        {
            "left": {"roster_id": "8", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "9", "starters": [{"pid": "222"}]},
        }
    ])
    html = build_scout_body(ctx)
    assert "No matchup found" in html


def _boom_bust_ctx():
    """Opponent with two starters: one steady, one boom/bust, from injected
    prior-season weekly scores (current season empty, as in Week 1)."""
    ctx = _ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}, {"pid": "333"}]},
        }
    ])
    ctx["rosters"][1]["players"] = ["222", "333"]
    ctx["rosters"][1]["starters"] = ["222", "333"]
    ctx["players_index"]["333"] = {"name": "Swing Guy", "pos": "WR", "team": "SF"}
    ctx["proj_by_week"] = {3: {"111": 21.0, "222": 18.4, "333": 12.0}}
    ctx["prior_pts_map"] = {
        "222": [14, 15, 14, 16, 15, 14, 15, 16, 14],       # steady WR
        "333": [2, 28, 3, 30, 1, 26, 4, 25],               # boom-or-bust WR
    }
    ctx["prior_season"] = 2025
    return ctx


def test_scout_renders_boom_bust_profiles():
    html = build_scout_body(_boom_bust_ctx())
    # Real distribution labels + floor–ceiling range, no fabrication.
    assert "Steady" in html
    assert "Boom/bust" in html
    assert "class='scout-profile" in html
    assert "boom/bust from weekly scores" in html


def test_scout_profile_absent_without_scores():
    # No injected history and empty maps -> no profile chip, no crash.
    ctx = _ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}]},
        }
    ])
    html = build_scout_body(ctx)
    assert "class='scout-profile" not in html
    assert "Their threats" in html


def test_scout_volatility_read_line():
    # Four boom/bust starters -> the high-variance one-line read fires.
    ctx = _ctx([
        {
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [
                {"pid": "222"}, {"pid": "333"}, {"pid": "444"}, {"pid": "555"},
            ]},
        }
    ])
    ctx["rosters"][1]["players"] = ["222", "333", "444", "555"]
    ctx["rosters"][1]["starters"] = ["222", "333", "444", "555"]
    for pid in ("333", "444", "555"):
        ctx["players_index"][pid] = {"name": f"WR {pid}", "pos": "WR", "team": "SF"}
    swingy = [2, 28, 3, 30, 1, 26, 4, 25]
    ctx["prior_pts_map"] = {pid: list(swingy) for pid in ("222", "333", "444", "555")}
    ctx["prior_season"] = 2025
    html = build_scout_body(ctx)
    assert "High-variance lineup" in html


def _gameplan_ctx():
    """Fuller lineups so slot groups, threats and soft spots all compute."""
    players = {
        "q1": {"name": "Josh Allen", "pos": "QB", "team": "BUF"},
        "r1": {"name": "Bijan Robinson", "pos": "RB", "team": "ATL"},
        "r2": {"name": "Breece Hall", "pos": "RB", "team": "NYJ"},
        "w1": {"name": "Ja'Marr Chase", "pos": "WR", "team": "CIN"},
        "w2": {"name": "Garrett Wilson", "pos": "WR", "team": "NYJ"},
        "t1": {"name": "Trey McBride", "pos": "TE", "team": "ARI"},
        "b1": {"name": "Bench Back", "pos": "RB", "team": "DAL"},
        "oq": {"name": "Justin Herbert", "pos": "QB", "team": "LAC"},
        "or1": {"name": "Saquon Barkley", "pos": "RB", "team": "PHI"},
        "or2": {"name": "Jahmyr Gibbs", "pos": "RB", "team": "DET"},
        "ow1": {"name": "Tyreek Hill", "pos": "WR", "team": "MIA"},
        "ow2": {"name": "Amon-Ra St. Brown", "pos": "WR", "team": "DET"},
        "ot1": {"name": "Mark Andrews", "pos": "TE", "team": "BAL"},
        "ob1": {"name": "Weak Bench", "pos": "WR", "team": "NYG"},
    }
    proj = {"q1": 24.0, "r1": 18.0, "r2": 12.0, "w1": 19.0, "w2": 13.0,
            "t1": 11.0, "b1": 15.0, "oq": 22.0, "or1": 20.0, "or2": 16.0,
            "ow1": 17.0, "ow2": 15.0, "ot1": 9.4, "ob1": 6.0}
    mine = ["q1", "r1", "r2", "w1", "w2", "t1"]
    theirs = ["oq", "or1", "or2", "ow1", "ow2", "ot1"]
    return {
        "viewer": {"viewer_roster_id": "1"},
        "platform": "sleeper",
        "league_id": "L1",
        "season": 2026,
        "current_week": 8,
        "offseason_mode": False,
        "roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX"],
        "rosters": [
            {"roster_id": 1, "players": mine + ["b1"], "starters": mine,
             "settings": {"wins": 5, "losses": 2}},
            {"roster_id": 2, "players": theirs + ["ob1"], "starters": theirs,
             "settings": {"wins": 4, "losses": 3}},
        ],
        "roster_map": {"1": "You", "2": "Fire Riley"},
        "standings_map": {"1": {"wins": 5, "losses": 2},
                          "2": {"wins": 4, "losses": 3}},
        "players_index": players,
        "matchups_by_week": {8: [{
            "left": {"roster_id": "1", "starters": [{"pid": p} for p in mine]},
            "right": {"roster_id": "2", "starters": [{"pid": p} for p in theirs]},
        }]},
        "statuses": {8: {"statuses": {"ot1": "O"}}},
        "proj_by_week": {8: proj},
        "weekly_pts_map": {},
        "prior_pts_map": {},
        "prior_season": None,
    }


def test_scout_gameplan_layout():
    html = build_scout_body(_gameplan_ctx())
    # Verdict: 97.0 vs 99.4, so underdogs by 2.4, with the win-prob chip/bar.
    assert "scout-verdict" in html
    assert "You are underdogs by" in html
    assert "win prob" in html
    assert "scout-wpbar" in html
    assert "97.0 vs 99.4 proj" in html
    # Plan rows derived from the slot edges (QB +2.0, TE +1.6, RB -6.0).
    assert "scout-plan-row pr-win" in html
    assert "Win it at QB" in html
    assert "Win it at TE" in html
    assert "scout-plan-row pr-risk" in html
    assert "Survive at RB" in html
    # Positional Edge is always open (no accordion anywhere).
    assert "Positional Edge" in html
    assert "<details" not in html
    # Threats: top 4 visible, the rest behind the show-all toggle.
    assert "Their threats" in html
    assert "scout-threat-extra" in html
    assert "Show all 6 starters" in html
    assert "scout-trow" in html
    # Soft spots: lowest starter, thin bench, status watch, the read.
    assert "Soft spots + your pivots" in html
    assert "TE · 9.4" in html
    assert "Mark Andrews is the lowest skill starter on either side." in html
    assert "Bench · thin" in html
    assert "Mark Andrews may not play." in html
    assert "The read:" in html
    # No apply-style action anywhere in the report.
    assert "Apply" not in html


def _def_pivot_ctx(bench_rb_proj, opp_rb_projs):
    """Screenshot scenario: their DEF is the lowest starter (4.7) and a bench
    RB projects 14.8. The RB can never take the DEF slot."""
    players = {
        "q1": {"name": "You QB", "pos": "QB", "team": "BUF"},
        "oq": {"name": "Opp QB", "pos": "QB", "team": "JAX"},
        "or1": {"name": "Opp RB One", "pos": "RB", "team": "TEN"},
        "or2": {"name": "Opp RB Two", "pos": "RB", "team": "LV"},
        "ow1": {"name": "Opp WR", "pos": "WR", "team": "LAC"},
        "ot1": {"name": "Opp TE", "pos": "TE", "team": "SF"},
        "od1": {"name": "Chicago Bears", "pos": "DEF", "team": "CHI"},
        "ob1": {"name": "Javonte Williams", "pos": "RB", "team": "DAL"},
    }
    proj = {"q1": 25.0, "oq": 16.0, "or1": opp_rb_projs[0], "or2": opp_rb_projs[1],
            "ow1": 15.0, "ot1": 14.0, "od1": 4.7, "ob1": bench_rb_proj}
    theirs = ["oq", "or1", "or2", "ow1", "ot1", "od1"]
    return {
        "viewer": {"viewer_roster_id": "1"},
        "platform": "sleeper",
        "league_id": "L1",
        "season": 2026,
        "current_week": 15,
        "offseason_mode": False,
        "roster_positions": ["QB", "RB", "RB", "WR", "TE", "DEF"],
        "rosters": [
            {"roster_id": 1, "players": ["q1"], "starters": ["q1"],
             "settings": {"wins": 8, "losses": 6}},
            {"roster_id": 2, "players": theirs + ["ob1"], "starters": theirs,
             "settings": {"wins": 7, "losses": 7}},
        ],
        "roster_map": {"1": "You", "2": "Rival"},
        "standings_map": {"1": {"wins": 8, "losses": 6}, "2": {"wins": 7, "losses": 7}},
        "players_index": players,
        "matchups_by_week": {15: [{
            "left": {"roster_id": "1", "starters": [{"pid": "q1"}]},
            "right": {"roster_id": "2", "starters": [{"pid": p} for p in theirs]},
        }]},
        "statuses": {15: {"statuses": {}}},
        "proj_by_week": {15: proj},
        "weekly_pts_map": {},
        "prior_pts_map": {},
        "prior_season": None,
    }


def test_scout_bench_rb_never_pivots_for_def():
    # Bench RB (14.8) beats only the DEF (4.7); both starting RBs are higher,
    # so there is no legal pivot at all.
    html = build_scout_body(_def_pivot_ctx(14.8, (18.9, 16.0)))
    assert "Bench \u00b7 thin" in html or "Bench · thin" in html
    assert "out-projects their DEF" not in html
    assert "Javonte Williams (14.8) out-projects" not in html


def test_scout_bench_rb_pivots_for_rb_starter_not_def():
    # Bench RB (14.8) beats their RB2 (12.9): the live pivot names the RB
    # starter he can actually replace, never the DEF.
    html = build_scout_body(_def_pivot_ctx(14.8, (18.9, 12.9)))
    assert "Bench · live" in html
    assert "Javonte Williams (14.8) out-projects their RB2 starter Opp RB Two (12.9)" in html
    assert "out-projects their DEF" not in html


def test_scout_soft_spots_skip_def_as_lowest():
    # The DEF (4.7) is the lowest starter overall, but soft spots rank skill
    # starters: the TE (14.0) is the lowest of those here.
    html = build_scout_body(_def_pivot_ctx(14.8, (18.9, 12.9)))
    assert "DEF · 4.7" not in html
    assert "Chicago Bears is the lowest" not in html


def test_scout_threats_rank_by_ceiling_when_opponent_trails():
    ctx = _boom_bust_ctx()
    # You are heavily favored on projection, so they need ceilings to flip it.
    ctx["proj_by_week"] = {3: {"111": 35.0, "222": 18.4, "333": 12.0}}
    html = build_scout_body(ctx)
    assert "ranked by ceiling" in html
    threats = html.split("Their threats", 1)[1]
    # Swing Guy's ceiling (boom/bust history up to 30) outranks the steady
    # Rival Star's higher projection.
    assert threats.index("Swing Guy") < threats.index("Rival Star")
    assert "swing" in threats
    assert "Can flip it alone" in threats


def test_scout_showall_handler_is_delegated_in_hub():
    # The fragment is swapped in with innerHTML, so an inline script in
    # scout_page can never run. The toggle must live in the hub page as a
    # document-level delegated handler.
    from pathlib import Path
    hub = Path(__file__).resolve().parents[1] / "dashboard_services" / "pages" / "weekly_hub_page.py"
    src = hub.read_text()
    assert "_WK_SCOUT_SHOWALL_JS" in src
    assert "__wkScoutShowAllBound" in src
    assert "closest('[data-showall]')" in src
    html = build_scout_body(_gameplan_ctx())
    assert "data-showall" in html
    assert "<script>" not in html
