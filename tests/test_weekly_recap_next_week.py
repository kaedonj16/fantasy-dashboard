"""Guards the deterministic 'game of the week' pick in the weekly recap.

The AI only narrates the pick; Python chooses which game leads by combining
seven normalized signals (playoff stakes, projected closeness, all-play
strength, a rivalry angle, star-availability drama, momentum, division
stakes) and records *why* it won.
These tests pin that scoring and the reason it surfaces.

weekly_recap imports pandas at module load, so the whole module is skipped in
the base suite when pandas isn't installed.
"""
import re

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

from dashboard_services.ai.weekly_recap import (  # noqa: E402
    _all_play_strength,
    _build_next_week_preview,
    _full_roster_pool,
    _last_place_stakes,
    _league_is_dynasty,
    _proj_win_prob,
    _prior_series,
    _regular_stakes,
    _render_next_week_html,
    _starter_flags,
)


def _text(markup):
    """Visible text of rendered markup (team/player names may be wrapped in
    modal-trigger spans, so exact-phrase checks run on the stripped text)."""
    return re.sub(r"<[^>]+>", "", markup)


def _fin_row(week, mid, rid, pts, opp):
    return {"week": week, "matchup_id": mid, "roster_id": rid,
            "points": pts, "points_against": opp, "finalized": True}


def _storyline(rid, team, rank, record="4-2", streak="W1"):
    return {"rid": str(rid), "team": team, "rank_after": rank,
            "record_after": record, "streak": streak}


def _starter(pid, name, pos="RB", nfl="KC"):
    return {"pid": pid, "name": name, "pos": pos, "nfl": nfl}


def _matchup(rid_a, rid_b, starters_a=None, starters_b=None, bench_a=None, bench_b=None):
    return {
        "left": {"roster_id": str(rid_a), "starters": starters_a or [], "bench": bench_a or []},
        "right": {"roster_id": str(rid_b), "starters": starters_b or [], "bench": bench_b or []},
    }


def _nctx(matchups, **kw):
    base = {"matchups": matchups, "proj_by_pid": {}, "player_index": {},
            "value_by_pid": {}, "playing_teams": set(), "is_playoff": False,
            "playoff_round_label": "Playoff game", "as_of": "Tue Nov 04"}
    base.update(kw)
    return base


# ── pure helpers ───────────────────────────────────────────────────────────────

def test_prior_series_counts_only_meetings_between_the_two():
    df = pd.DataFrame([
        _fin_row(1, 10, "1", 120, 100), _fin_row(1, 10, "2", 100, 120),  # 1 beat 2
        _fin_row(2, 11, "1", 90, 110), _fin_row(2, 11, "3", 110, 90),    # unrelated
        _fin_row(3, 12, "1", 105, 130), _fin_row(3, 12, "2", 130, 105),  # 2 beat 1
    ])
    # (meetings, a wins, b wins, most recent margin: week 3 was 105-130)
    assert _prior_series(df, "1", "2", upto_week=5) == (2, 1, 1, 25.0)


def test_all_play_strength_rewards_high_scoring_regardless_of_record():
    # Team 3 scores highest every week -> highest all-play pct even if unlucky h2h.
    df = pd.DataFrame([
        _fin_row(1, 1, "1", 100, 0), _fin_row(1, 1, "2", 90, 0), _fin_row(1, 2, "3", 130, 0),
        _fin_row(2, 3, "1", 95, 0), _fin_row(2, 3, "2", 85, 0), _fin_row(2, 4, "3", 140, 0),
    ])
    strength = _all_play_strength(df, upto_week=2)
    assert strength["3"] > strength["1"] > strength["2"]
    assert strength["3"] == pytest.approx(1.0)


def test_proj_win_prob_is_a_coinflip_for_equal_projections():
    a = [_starter("a1", "A1"), _starter("a2", "A2")]
    b = [_starter("b1", "B1"), _starter("b2", "B2")]
    proj = {"a1": 15, "a2": 15, "b1": 15, "b2": 15}
    assert _proj_win_prob(a, b, proj) == pytest.approx(0.5, abs=1e-6)
    # Heavier projected team is favored.
    proj_lopsided = {"a1": 30, "a2": 30, "b1": 5, "b2": 5}
    assert _proj_win_prob(a, b, proj_lopsided) > 0.8


def test_starter_flags_split_out_questionable_and_bye_with_impact():
    starters = [
        _starter("p1", "Out Star", nfl="KC"),
        _starter("p2", "Q Guy", nfl="KC"),
        _starter("p3", "Bye Guy", nfl="DET"),   # DET not playing next week
        _starter("p4", "Healthy", nfl="KC"),
    ]
    pidx = {"p1": {"injury_status": "OUT"}, "p2": {"injury_status": "QUESTIONABLE"}}
    proj = {"p1": 20.0, "p2": 10.0, "p3": 12.0, "p4": 18.0}
    out, maybe, byes, risk = _starter_flags(
        starters, pidx, proj, {}, playing_teams={"KC"},
    )
    assert [p["name"] for p in out] == ["Out Star"]
    assert [p["name"] for p in maybe] == ["Q Guy"]
    assert [p["name"] for p in byes] == ["Bye Guy"]
    # risk = 20*0.5 (out: gone, half) + 10 (questionable: full, the suspense)
    #        + 12*0.5 (bye) = 26
    assert risk == pytest.approx(26.0)


def test_regular_stakes_flags_a_win_and_in_finale():
    # Both teams sit right on the cutline (6) in the final regular week.
    val, label = _regular_stakes(6, 7, playoff_teams=6, weeks_left_after=0, has_bye_seed=True)
    assert label == "Win-and-in"
    assert val >= 0.9


# ── bottom stakes (last place / the 1.01) ─────────────────────────────────────

def test_last_place_stakes_dynasty_finale_decider():
    # Last (12th, 2 wins) vs second-last (11th, 3 wins), final week, dynasty:
    # the loser finishes last and takes the 1.01.
    val, label = _last_place_stakes(12, 11, 2, 3, num_teams=12,
                                    weeks_left_after=0, is_dynasty=True)
    assert val == pytest.approx(1.0)
    assert label == "Loser locks up the 1.01"


def test_last_place_stakes_redraft_label_has_no_draft_claim():
    val, label = _last_place_stakes(12, 11, 2, 3, num_teams=12,
                                    weeks_left_after=0, is_dynasty=False)
    assert val == pytest.approx(1.0)
    assert label == "Loser finishes last"


def test_last_place_stakes_locked_last_scores_zero():
    # Last is two wins behind with only the finale left: even winning the
    # head-to-head cannot save them, so the game decides nothing.
    val, label = _last_place_stakes(12, 11, 1, 3, num_teams=12,
                                    weeks_left_after=0, is_dynasty=True)
    assert val == 0.0
    assert label is None


def test_last_place_stakes_silent_before_the_last_three_weeks():
    val, label = _last_place_stakes(12, 11, 2, 3, num_teams=12,
                                    weeks_left_after=3, is_dynasty=True)
    assert val == 0.0
    assert label is None


def test_last_place_stakes_ignores_mid_table_games():
    val, label = _last_place_stakes(6, 7, 5, 5, num_teams=12,
                                    weeks_left_after=0, is_dynasty=True)
    assert val == 0.0
    assert label is None


def test_league_is_dynasty_classification():
    assert _league_is_dynasty({"settings": {"type": 2}}) is True
    assert _league_is_dynasty({"settings": {"type": 0}}) is False
    assert _league_is_dynasty({"settings": {"type": 1}}) is False
    assert _league_is_dynasty({"settings": {}}, platform="espn") is False
    assert _league_is_dynasty({"settings": {}}, platform="yahoo") is False
    assert _league_is_dynasty({"settings": {"league_type": "keeper"}}) is False


def test_bottom_two_finale_beats_a_mid_table_game():
    # Week 14 GOTW case: #11 vs #12 in the finale (both on losing skids,
    # low all-play strength) must beat a generic mid-table game, because
    # the loser locks up last place and the 1.01.
    df = pd.DataFrame([
        _fin_row(1, 1, "11", 80, 120), _fin_row(1, 1, "12", 75, 120),
        _fin_row(1, 2, "5", 110, 100), _fin_row(1, 2, "6", 105, 100),
    ])
    storylines = {
        "11": _storyline(11, "Kilo", 11, record="3-10", streak="L4"),
        "12": _storyline(12, "Lima", 12, record="2-11", streak="L5"),
        "5": _storyline(5, "Echo", 7, record="6-7", streak="W1"),
        "6": _storyline(6, "Foxtrot", 8, record="6-7", streak="L1"),
    }
    k = [_starter("k1", "K1"), _starter("k2", "K2")]
    li = [_starter("l1", "L1"), _starter("l2", "L2")]
    e = [_starter("e1", "E1"), _starter("e2", "E2")]
    f = [_starter("f1", "F1"), _starter("f2", "F2")]
    proj = {p: 15 for p in ("k1", "k2", "l1", "l2", "e1", "e2", "f1", "f2")}
    nctx = _nctx([_matchup("11", "12", k, li), _matchup("5", "6", e, f)],
                 proj_by_pid=proj)
    preview = _build_next_week_preview(
        df, storylines, selected_week=13, playoff_start=15, playoff_teams=6,
        num_teams=12, nctx=nctx, is_dynasty=True,
    )
    got = preview["game_of_the_week"]
    assert {got["team_a"], got["team_b"]} == {"Kilo", "Lima"}
    assert got["why"] == "Loser locks up the 1.01"
    assert got["top_factor"] == "stakes"


def test_bottom_two_game_is_quiet_early_in_the_season():
    # Same pairing in Week 6 (8 weeks left after): no bottom stakes, so
    # the game must NOT be carried by a last-place storyline.
    val, _label = _last_place_stakes(12, 11, 1, 1, num_teams=12,
                                     weeks_left_after=8, is_dynasty=True)
    assert val == 0.0


# ── selection ──────────────────────────────────────────────────────────────────

def test_playoff_bubble_decider_beats_a_higher_ranked_blowout():
    # Game A: #1 (proj blowout) vs #9. Game B: two bubble teams (#6, #7), a coin
    # flip, in the last regular week -> the bubble game must be game of the week.
    df = pd.DataFrame([
        _fin_row(1, 1, "1", 150, 80), _fin_row(1, 1, "9", 80, 150),
        _fin_row(1, 2, "6", 100, 99), _fin_row(1, 2, "7", 99, 100),
    ])
    storylines = {
        "1": _storyline(1, "Alpha", 1), "9": _storyline(9, "India", 9),
        "6": _storyline(6, "Foxtrot", 6), "7": _storyline(7, "Golf", 7),
    }
    a = [_starter("a1", "A1"), _starter("a2", "A2")]
    nine = [_starter("i1", "I1"), _starter("i2", "I2")]
    f = [_starter("f1", "F1"), _starter("f2", "F2")]
    g = [_starter("g1", "G1"), _starter("g2", "G2")]
    proj = {"a1": 40, "a2": 40, "i1": 5, "i2": 5,   # lopsided
            "f1": 15, "f2": 15, "g1": 15, "g2": 15}  # coin flip
    nctx = _nctx([_matchup("1", "9", a, nine), _matchup("6", "7", f, g)], proj_by_pid=proj)
    preview = _build_next_week_preview(
        df, storylines, selected_week=12, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    got = preview["game_of_the_week"]
    assert {got["team_a"], got["team_b"]} == {"Foxtrot", "Golf"}
    assert got["why"] in ("Win-and-in", "Playoff bubble decider")


def test_star_watch_surfaces_the_missing_player_as_the_why():
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {"1": _storyline(1, "Alpha", 5), "2": _storyline(2, "Bravo", 6)}
    b = [_starter("b1", "Bijan", nfl="ATL"), _starter("b2", "B2", nfl="ATL")]
    pidx = {"b1": {"injury_status": "QUESTIONABLE"}}
    proj = {"b1": 21.0, "b2": 12.0}
    nctx = _nctx([_matchup("1", "2", starters_b=b)], proj_by_pid=proj, player_index=pidx,
                 playing_teams={"ATL"})
    preview = _build_next_week_preview(
        df, storylines, selected_week=3, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    got = preview["game_of_the_week"]
    # A questionable star is the suspense case the drama signal headlines;
    # a confirmed OUT counts half in the risk total (see _starter_flags).
    assert got["why"] == "Star on the shelf: Bijan (QUESTIONABLE)"
    assert got["maybe_b"] and got["maybe_b"][0]["proj"] == 21.0


def test_playoff_week_uses_the_round_label_as_the_why():
    df = pd.DataFrame([_fin_row(13, 1, "1", 120, 80), _fin_row(13, 1, "2", 80, 120)])
    storylines = {"1": _storyline(1, "Alpha", 1), "2": _storyline(2, "Bravo", 4)}
    nctx = _nctx([_matchup("1", "2")], is_playoff=True, playoff_round_label="Semifinal")
    preview = _build_next_week_preview(
        df, storylines, selected_week=14, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    assert preview["is_playoff"] is True
    assert preview["game_of_the_week"]["why"] == "Semifinal"


def test_render_shows_matchup_availability_and_blurb():
    # The card is a centered title + matchup + AI blurb + notable outs section
    # (one column per side).
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {"1": _storyline(1, "Alpha", 1), "2": _storyline(2, "Bravo", 2)}
    b = [_starter("b1", "Bijan", nfl="ATL")]
    nctx = _nctx([_matchup("1", "2", starters_b=b)], player_index={"b1": {"injury_status": "OUT"}},
                 proj_by_pid={"b1": 20.0}, playing_teams={"ATL"})
    preview = _build_next_week_preview(
        df, storylines, selected_week=6, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    out = _render_next_week_html(preview, "Top two teams in the league, going at it.")
    assert "Game of the Week" in out                      # title
    assert "Alpha" in out and "Bravo" in out              # the matchup sides
    assert "Bravo outs" in _text(out)                           # outs column for team b
    assert "Bijan" in out                                # notable out player
    assert "Out" in out                                  # status badge
    assert "Top two teams in the league, going at it." in out   # AI blurb


def test_render_centered_matchup_structure():
    # Centered layout: hero projections, two-color win bar, no kicker.
    preview = {
        "next_week": 5,
        "game_of_the_week": {
            "team_a": "Alpha", "team_b": "Bravo",
            "record_a": "4-0", "record_b": "2-2",
            "rank_a": 1, "rank_b": 4,
            "proj_a": 144.4, "proj_b": 150.8,
            "win_prob_a": 41,
            "out_a": [], "maybe_a": [], "bye_a": [],
            "out_b": [], "maybe_b": [], "bye_b": [],
        },
    }
    out = _render_next_week_html(preview, "Blurb.")
    assert "NEXT WEEK" not in out                         # no duplicate kicker
    assert "br-gotw-proj-hero" in out                     # hero projection numbers
    assert "144.4" in out and "150.8" in out
    assert "br-gotw-winbar" in out                        # two-color win-prob bar
    assert "41%" in out and "59%" in out
    assert "br-gotw-blurb" in out                         # centered blurb
    assert "br-gotw-outs-grid" not in out                # no outs section when empty


def test_render_outs_columns_are_per_side():
    # Outs are split: each side's column only names that side's team.
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {"1": _storyline(1, "Alpha", 1), "2": _storyline(2, "Bravo", 2)}
    a = [_starter("a1", "Adams", nfl="GB")]
    b = [_starter("b1", "Bijan", nfl="ATL")]
    nctx = _nctx([_matchup("1", "2", starters_a=a, starters_b=b)],
                 player_index={"a1": {"injury_status": "OUT"}, "b1": {"injury_status": "OUT"}},
                 proj_by_pid={"a1": 18.0, "b1": 20.0}, playing_teams={"ATL", "GB"})
    preview = _build_next_week_preview(
        df, storylines, selected_week=6, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    out = _render_next_week_html(preview, "Blurb.")
    assert "Alpha outs" in _text(out) and "Bravo outs" in _text(out)
    assert "Adams" in out and "Bijan" in out
    # Two per-side columns, not one merged list.
    assert out.count("br-gotw-outs-col") >= 2


def test_outs_columns_pinned_to_their_own_side_in_css():
    # Regression: the renderer only emits a column for a team that has outs.
    # Without an explicit grid-column pin, grid auto-placement drops a lone
    # right-side (b) column into the left track, so the right team's outs
    # rendered under the left team.
    from pathlib import Path
    css = (Path(__file__).resolve().parents[1] / "static" / "dashboard.css").read_text()
    assert ".br-gotw-outs-a {\n    grid-column: 1;" in css
    assert ".br-gotw-outs-b {\n    grid-column: 2;" in css
    # Mobile stacks to a single track; both columns must be re-pinned to it
    # so the desktop pin cannot push side b into a phantom second track.
    assert ".br-gotw-outs-a, .br-gotw-outs-b { grid-column: 1; }" in css


def test_render_hides_outs_section_when_no_notable_outs():
    # Scrub-level outs (low projection) do not earn a section.
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {"1": _storyline(1, "Alpha", 1), "2": _storyline(2, "Bravo", 2)}
    b = [_starter("b1", "Scrub", nfl="ATL")]
    nctx = _nctx([_matchup("1", "2", starters_b=b)], player_index={"b1": {"injury_status": "OUT"}},
                 proj_by_pid={"b1": 2.0}, playing_teams={"ATL"})
    preview = _build_next_week_preview(
        df, storylines, selected_week=6, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    out = _render_next_week_html(preview, "Blurb.")
    assert "Notable outs" not in out
    assert "Scrub" not in out


def test_no_matchups_yields_no_preview():
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90)])
    assert _build_next_week_preview(df, {}, 6, 14, 6, 10, _nctx([])) is None
    assert _render_next_week_html(None, "") == ""


def test_full_roster_pool_dedupes_and_skips_empty_slots():
    pool = _full_roster_pool({
        "starters": [_starter("p1", "One"), None, _starter("p2", "Two")],
        "bench": [_starter("p2", "Two"), _starter("p3", "Three"), None],
    })
    assert [p["pid"] for p in pool] == ["p1", "p2", "p3"]


def test_preview_flags_benched_players_as_notable_outs():
    # The reported gap: a benched Questionable player and a benched bye-week
    # star never surfaced because only slotted starters were scanned.
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {"1": _storyline(1, "Alpha", 5), "2": _storyline(2, "Bravo", 6)}
    a_starters = [_starter("a1", "Healthy", nfl="ATL")]
    a_bench = [_starter("a2", "Q Back", nfl="ATL"), _starter("a3", "Bye Star", nfl="DET")]
    nctx = _nctx(
        [_matchup("1", "2", starters_a=a_starters, bench_a=a_bench)],
        player_index={"a2": {"injury_status": "QUESTIONABLE"}},
        proj_by_pid={"a1": 15.0, "a2": 12.0},  # a3 on bye: no live projection
        avg_proj_by_pid={"a3": 17.5},          # typical week -> impact 17.5
        playing_teams={"ATL"},
    )
    preview = _build_next_week_preview(
        df, storylines, selected_week=6, playoff_start=14, playoff_teams=6, num_teams=10, nctx=nctx,
    )
    got = preview["game_of_the_week"]
    assert [p["name"] for p in got["maybe_a"]] == ["Q Back"]
    assert [p["name"] for p in got["bye_a"]] == ["Bye Star"]
    out = _render_next_week_html(preview, "Blurb.")
    assert "Alpha outs" in _text(out)
    assert "Q Back" in out and "Questionable" in out
    assert "Bye Star" in out and "Bye" in out


def test_starter_flags_falls_back_to_typical_week_then_value():
    # No live projection (bye): typical-week average wins over dynasty value;
    # value is the last resort.
    pool = [_starter("p1", "Bye Star", nfl="DET"), _starter("p2", "Deep Stash", nfl="DET")]
    out, maybe, byes, risk = _starter_flags(
        pool, {}, {}, {"p1": 6000.0, "p2": 6000.0}, playing_teams={"KC"},
        avg_proj_by_pid={"p1": 17.5},
    )
    by_name = {p["name"]: p for p in byes}
    assert by_name["Bye Star"]["impact"] == pytest.approx(17.5)
    assert by_name["Deep Stash"]["impact"] == pytest.approx(20.0)  # 6000/300
    # risk = (17.5 + 20.0) * 0.5 for byes
    assert risk == pytest.approx(18.75)


def test_render_bye_notability_uses_value_fallback():
    # A bye-week star with no projection still clears the bar via dynasty
    # value; a scrub on bye does not.
    preview = {
        "next_week": 5,
        "game_of_the_week": {
            "team_a": "Alpha", "team_b": "Bravo",
            "record_a": "4-0", "record_b": "2-2",
            "rank_a": 1, "rank_b": 4,
            "out_a": [], "maybe_a": [],
            "bye_a": [
                {"name": "Star", "pos": "RB", "status": "BYE",
                 "proj": 0.0, "value": 6000.0, "impact": 20.0},
                {"name": "Scrub", "pos": "WR", "status": "BYE",
                 "proj": 0.0, "value": 900.0, "impact": 3.0},
            ],
            "out_b": [], "maybe_b": [], "bye_b": [],
        },
    }
    out = _render_next_week_html(preview, "Blurb.")
    assert "Alpha outs" in _text(out)
    assert "Star" in out
    assert "Scrub" not in out


def test_outs_carry_ppg_and_render_it():
    # _starter_flags stores the typical-week average as ppg; the render shows
    # it for players that have one and omits it for value-fallback players.
    pool = [_starter("p1", "Bye Star", nfl="DET"), _starter("p2", "Deep Stash", nfl="DET")]
    out, maybe, byes, risk = _starter_flags(
        pool, {}, {}, {"p1": 6000.0, "p2": 6000.0}, playing_teams={"KC"},
        avg_proj_by_pid={"p1": 17.5},
    )
    by_name = {p["name"]: p for p in byes}
    assert by_name["Bye Star"]["ppg"] == pytest.approx(17.5)
    assert by_name["Deep Stash"]["ppg"] is None  # value fallback only: unknown PPG

    preview = {
        "next_week": 5,
        "game_of_the_week": {
            "team_a": "Alpha", "team_b": "Bravo",
            "record_a": "4-0", "record_b": "2-2",
            "rank_a": 1, "rank_b": 4,
            "out_a": [], "maybe_a": [],
            "bye_a": [
                {"name": "Bye Star", "pos": "RB", "status": "BYE",
                 "proj": 0.0, "value": 6000.0, "impact": 17.5, "ppg": 17.5},
                {"name": "Deep Stash", "pos": "WR", "status": "BYE",
                 "proj": 0.0, "value": 6000.0, "impact": 20.0, "ppg": None},
            ],
            "out_b": [], "maybe_b": [],
            "bye_b": [
                {"name": "Bryce Young", "pos": "QB", "status": "BYE",
                 "proj": 0.0, "value": 5000.0, "impact": 15.2, "ppg": 15.2},
            ],
        },
    }
    out = _render_next_week_html(preview, "Blurb.")
    assert "17.5 PPG" in out
    assert out.count("br-gotw-out-ppg") == 2  # only known-PPG players get one
    # Left column: pos · PPG; right column mirrors fully: PPG · pos · name.
    # The dot separator only renders where a PPG is shown.
    assert out.index("br-gotw-out-pos'>RB</span><span class='br-gotw-out-sep'>·</span>"
                      "<span class='br-gotw-out-ppg'>17.5 PPG") > 0
    assert out.index("15.2 PPG</span><span class='br-gotw-out-sep'>·</span>"
                      "<span class='br-gotw-out-pos'>QB</span>"
                      "<span class='br-gotw-out-nm'>Bryce Young</span>") > 0
    assert out.count("br-gotw-out-sep") == 2


# ── picker v2 ─────────────────────────────────────────────────────────────────

def test_strength_geometric_mean_prefers_two_good_teams(monkeypatch):
    # 1.0 + 0.45 averages HIGHER than 0.7 + 0.7 (0.725 vs 0.70), so the old
    # arithmetic mean picked the elite-vs-weak game. The geometric mean
    # (0.67 vs 0.70) must pick the two-good-teams game.
    import dashboard_services.ai.weekly_recap as wr
    monkeypatch.setattr(wr, "_all_play_strength",
                        lambda df, w: {"1": 1.0, "2": 0.45, "3": 0.7, "4": 0.7})
    # Week-1 results pair 1v3 and 2v4 so neither preview game is a rematch.
    df = pd.DataFrame([
        _fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "3", 90, 100),
        _fin_row(1, 2, "2", 100, 90), _fin_row(1, 2, "4", 90, 100),
    ])
    storylines = {str(i): _storyline(i, f"T{i}", 5) for i in (1, 2, 3, 4)}
    nctx = _nctx([_matchup("1", "2"), _matchup("3", "4")])
    preview = _build_next_week_preview(
        df, storylines, selected_week=3, playoff_start=14, playoff_teams=6,
        num_teams=4, nctx=nctx)
    got = preview["game_of_the_week"]
    assert {got["team_a"], got["team_b"]} == {"T3", "T4"}


def test_division_signal_breaks_a_tie(monkeypatch):
    import dashboard_services.ai.weekly_recap as wr
    monkeypatch.setattr(wr, "_all_play_strength",
                        lambda df, w: {str(i): 0.6 for i in (1, 2, 3, 4)})
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {str(i): _storyline(i, f"T{i}", 5) for i in (1, 2, 3, 4)}
    storylines["1"].update({"division_name": "East", "division_rank": 1})
    storylines["2"].update({"division_name": "East", "division_rank": 2})
    storylines["3"].update({"division_name": "East", "division_rank": 3})
    storylines["4"].update({"division_name": "West", "division_rank": 1})
    nctx = _nctx([_matchup("1", "2"), _matchup("3", "4")])
    preview = _build_next_week_preview(
        df, storylines, selected_week=3, playoff_start=14, playoff_teams=6,
        num_teams=4, nctx=nctx)
    got = preview["game_of_the_week"]
    assert {got["team_a"], got["team_b"]} == {"T1", "T2"}
    assert "division" in " ".join(got["reasons"]).lower()


def test_pin_pair_keeps_the_saved_pick_on_top(monkeypatch):
    import dashboard_services.ai.weekly_recap as wr
    monkeypatch.setattr(wr, "_all_play_strength",
                        lambda df, w: {"1": 1.0, "2": 0.45, "3": 0.7, "4": 0.7})
    df = pd.DataFrame([_fin_row(1, 1, "1", 100, 90), _fin_row(1, 1, "2", 90, 100)])
    storylines = {str(i): _storyline(i, f"T{i}", 5) for i in (1, 2, 3, 4)}
    nctx = _nctx([_matchup("1", "2"), _matchup("3", "4")])
    preview = _build_next_week_preview(
        df, storylines, selected_week=3, playoff_start=14, playoff_teams=6,
        num_teams=4, nctx=nctx, pin_pair=("2", "1"))
    got = preview["game_of_the_week"]
    assert {got["team_a"], got["team_b"]} == {"T1", "T2"}


def test_write_once_guard_and_gotw_label_are_in_the_sources():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    recap_ai = (root / "dashboard_services/ai/weekly_recap.py").read_text()
    # The recap writer saves a fresh selection only when none exists yet.
    assert "existing_selection is None" in recap_ai
    assert "gotw_pin_pair=pin_pair" in recap_ai
    recap_page = (root / "dashboard_services/pages/recap_page.py").read_text()
    # The chip reads GOTW whether the pick was cached or recovered.
    assert '"GOTW (recovered)"' not in recap_page
    assert '"GOTW"' in recap_page
