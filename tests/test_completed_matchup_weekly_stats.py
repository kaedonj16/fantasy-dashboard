from dashboard_services import matchups as mmod


def test_position_stat_lines_include_requested_weekly_volume():
    stats = {
        "BUF": {
            "QB": {"josh allen": {"pass_cmp": 20, "pass_att": 30, "pass_yds": 250, "pass_td": 2, "int": 1, "rush_yds": 35, "rush_td": 1}},
            "RB": {"james cook": {"rush_att": 15, "rush_yds": 70, "rush_td": 1, "rec": 4, "tgt": 5, "rec_yds": 28, "rec_td": 0}},
            "WR": {"keon coleman": {"rec": 3, "tgt": 7, "rec_yds": 51, "rec_td": 1}},
        }
    }
    qb = mmod.format_player_stats(stats, "BUF", "QB", "Josh Allen")
    rb = mmod.format_player_stats(stats, "BUF", "RB", "James Cook")
    wr = mmod.format_player_stats(stats, "BUF", "WR", "Keon Coleman")
    # Flat shorthand: no PASS/RUSH/REC labels and no bullet, one comma
    # line where each stat carries its own unit word. A QB rushing line
    # with no recorded attempts shows yards only.
    assert qb == "20/30, 250 yds, 2 TD, 1 INT, 35 yds, 1 TD"
    assert rb == "15 car, 70 yds, 1 TD, 4/5 rec, 28 yds"
    assert wr == "3/7 rec, 51 yds, 1 TD"
    # rec_td 0 is dropped, not shown as "0 TD".
    assert "0 TD" not in rb


def test_stat_lines_match_the_approved_examples():
    stats = {
        "BUF": {
            "QB": {"qb one": {"pass_cmp": 30, "pass_att": 55, "pass_yds": 390, "pass_td": 2, "int": 2, "rush_att": 2, "rush_yds": 13, "rush_td": 0}},
            "RB": {"rb one": {"rush_att": 15, "rush_yds": 75, "rush_td": 1, "rec": 4, "tgt": 5, "rec_yds": 41, "rec_td": 0}},
        }
    }
    assert (
        mmod.format_player_stats(stats, "BUF", "QB", "QB One")
        == "30/55, 390 yds, 2 TD, 2 INT, 2 car, 13 yds"
    )
    assert (
        mmod.format_player_stats(stats, "BUF", "RB", "RB One")
        == "15 car, 75 yds, 1 TD, 4/5 rec, 41 yds"
    )


def test_stat_lines_flat_format_for_every_position():
    stats = {"BUF": {"WR": {"busy wr": {"rec": 9, "tgt": 12, "rec_yds": 98, "rec_td": 1}}}}
    assert (
        mmod.format_player_stats(stats, "BUF", "WR", "Busy WR")
        == "9/12 rec, 98 yds, 1 TD"
    )
    qb_stats = {"BUF": {"QB": {"josh allen": {
        "pass_cmp": 30, "pass_att": 55, "pass_yds": 390, "pass_td": 2,
        "int": 2, "rush_att": 2, "rush_yds": 13}}}}
    assert (
        mmod.format_player_stats(qb_stats, "BUF", "QB", "Josh Allen")
        == "30/55, 390 yds, 2 TD, 2 INT, 2 car, 13 yds"
    )
    rb_stats = {"BUF": {"RB": {"james cook": {
        "rush_att": 15, "rush_yds": 75, "rush_td": 1,
        "rec": 4, "tgt": 5, "rec_yds": 41}}}}
    assert (
        mmod.format_player_stats(rb_stats, "BUF", "RB", "James Cook")
        == "15 car, 75 yds, 1 TD, 4/5 rec, 41 yds"
    )


def test_stat_line_fum_lost_appends_at_the_end():
    qb_stats = {"BUF": {"QB": {"josh allen": {
        "pass_cmp": 24, "pass_att": 33, "pass_yds": 327, "pass_td": 3,
        "int": 1, "rush_att": 2, "rush_yds": 15, "fum_lost": 1}}}}
    assert (
        mmod.format_player_stats(qb_stats, "BUF", "QB", "Josh Allen")
        == "24/33, 327 yds, 3 TD, 1 INT, 2 car, 15 yds, 1 fum lost"
    )
    rb_stats = {"BUF": {"RB": {"james cook": {
        "rush_att": 15, "rush_yds": 75, "rush_td": 1,
        "rec": 4, "tgt": 5, "rec_yds": 41, "fum_lost": 2}}}}
    assert (
        mmod.format_player_stats(rb_stats, "BUF", "RB", "James Cook")
        == "15 car, 75 yds, 1 TD, 4/5 rec, 41 yds, 2 fum lost"
    )
    # fum_lost 0 is dropped, and a fumble-only line still renders.
    clean = {"BUF": {"RB": {"clean rb": {"rush_att": 10, "rush_yds": 40, "fum_lost": 0}}}}
    assert mmod.format_player_stats(clean, "BUF", "RB", "Clean RB") == "10 car, 40 yds"
    only = {"BUF": {"WR": {"fumbling wr": {"fum_lost": 1}}}}
    assert mmod.format_player_stats(only, "BUF", "WR", "Fumbling WR") == "1 fum lost"


def test_stat_line_zero_rules():
    stats = {
        "BUF": {
            # No TD anywhere: no TD segment at all.
            "RB": {"quiet rb": {"rush_att": 12, "rush_yds": 48, "rush_td": 0, "rec": 3, "tgt": 5, "rec_yds": 29, "rec_td": 0}},
            # Targeted but shut out: the 0-catch line stays visible.
            "WR": {"blanked wr": {"rec": 0, "tgt": 3, "rec_yds": 0, "rec_td": 0}},
        }
    }
    quiet = mmod.format_player_stats(stats, "BUF", "RB", "Quiet RB")
    assert quiet == "12 car, 48 yds, 3/5 rec, 29 yds"
    assert "TD" not in quiet
    assert mmod.format_player_stats(stats, "BUF", "WR", "Blanked WR") == "0/3 rec, 0 yds"


def test_stat_line_rush_group_comes_first_even_for_wr():
    stats = {"BUF": {"WR": {"gadget wr": {"rush_att": 2, "rush_yds": 18, "rec": 5, "tgt": 6, "rec_yds": 60}}}}
    assert (
        mmod.format_player_stats(stats, "BUF", "WR", "Gadget WR")
        == "2 car, 18 yds, 5/6 rec, 60 yds"
    )


def test_completed_week_renders_starter_stats_but_not_bench(monkeypatch):
    weekly = {"BUF": {"QB": {"starter qb": {"pass_yds": 200}}, "WR": {"bench wr": {"rec": 2, "tgt": 4, "rec_yds": 20}}}}
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda season, week: weekly)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_: {})
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB", "nfl": "BUF", "pts": 12.0}], "bench": [{"pid": "2", "name": "Bench WR", "pos": "WR", "nfl": "BUF", "pts": 0.0}], "pts_total": 12.0},
        "right": {"name": "Right", "roster_id": "2", "starters": [], "bench": [], "pts_total": 0.0},
    }
    html = mmod.render_matchup_slide("2025", matchup, 2, 2, {}, {}, {}, {}, {})
    assert "Starter QB" in html and "200 yds" in html
    assert "Bench WR" not in html and "2/4 rec, 20 yds" not in html
    assert "m-row--bench" not in html


def test_completed_week_keeps_canonical_stats_when_schedule_is_final(monkeypatch):
    weekly = {"BUF": {"QB": {"starter qb": {"pass_yds": 200}}}}
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_: weekly)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_: [{
        "teamAbv": "BUF", "opponent": "MIA", "gameStatusCode": "2",
        "gameDate": "20250907",
    }])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda rows: {"BUF": rows[0]})
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB", "nfl": "BUF", "pts": 12.0}], "pts_total": 12.0},
        "right": {"name": "Right", "roster_id": "2", "starters": [], "pts_total": 0.0},
    }
    rendered = mmod.render_matchup_slide("2025", matchup, 1, 1, {}, {}, {}, {}, {})
    assert "200 yds" in rendered


def test_shared_stat_resolver_handles_suffix_nickname_and_historical_team():
    stats = {"SEA": {"RB": {"ken walker": {"rush_att": 18, "rush_yds": 91}}},
             "NE": {"WR": {"stefon diggs": {"rec": 6, "tgt": 8, "rec_yds": 74}}}}
    assert mmod.format_player_stats(stats, "NYG", "RB", "Kenneth Walker III") == "18 car, 91 yds"
    assert mmod.format_player_stats(stats, "BUF", "WR", "Stefon Diggs") == "6/8 rec, 74 yds"
