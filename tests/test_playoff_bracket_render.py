"""Playoff Picture bracket renderer: true-tree layout, placement strip,
Toilet Bowl, and the build_full_bracket projection helper.

Fixtures are Sleeper-shaped (m/r/t1/t2/t1_from/t2_from/w/l, placement games
carry "p"). The renderer must never slash-join team names into a slot label
and never inject byes as fake Round 1 matches.
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")

from dashboard_services.service import playoff_bracket  # noqa: E402
from utils.standings import build_full_bracket, derive_or_project_bracket  # noqa: E402


NAMES = {
    "1": "Caleb's Casting Couch", "2": "Pittsburgh Pilots",
    "3": "Little Dike", "4": "Nunky Figgas",
    "5": "Never (Jamar) Chase a Ho!", "6": "Hit the (Sa)Quon",
    "7": "Make Kamaraca Great Again", "8": "Veiny Oilers",
    "9": "Trustfund QBs", "10": "Jeremiah pls save us",
}
SEEDS = {str(i): i for i in range(1, 11)}
META = {
    "1": {"record": "5-1", "pf": 998.9}, "2": {"record": "5-1", "pf": 969.6},
    "3": {"record": "4-2", "pf": 836.3}, "4": {"record": "3-3", "pf": 911.1},
    "5": {"record": "3-3", "pf": 795.6}, "6": {"record": "3-3", "pf": 709.8},
    "7": {"record": "2-4", "pf": 825.3}, "8": {"record": "2-4", "pf": 768.1},
    "9": {"record": "2-4", "pf": 767.9}, "10": {"record": "1-5", "pf": 621.3},
}


def _winners():
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "t1_from": None, "t2_from": None, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "t1_from": None, "t2_from": None, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t1_from": None, "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t1_from": None, "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 2, "m": 5, "t1": None, "t2": None, "t1_from": {"l": 1}, "t2_from": {"l": 2}, "w": None, "l": None, "p": 5},
        {"r": 3, "m": 6, "t1": None, "t2": None, "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None, "p": 1},
        {"r": 3, "m": 7, "t1": None, "t2": None, "t1_from": {"l": 3}, "t2_from": {"l": 4}, "w": None, "l": None, "p": 3},
    ]


def _losers():
    return [
        {"r": 1, "m": 1, "t1": 7, "t2": 10, "t1_from": None, "t2_from": None, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 8, "t2": 9, "t1_from": None, "t2_from": None, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": None, "t2": None, "t1_from": {"w": 1}, "t2_from": {"w": 2}, "w": None, "l": None, "p": 1},
    ]


def _sleeper_losers():
    """Sleeper's real losers shape (Blackedraw): the final is fed by
    winner links, and a placement game by loser links. Sleeper records
    the advancing team (the points-loser) in w."""
    return [
        {"r": 1, "m": 1, "t1": 7, "t2": 10, "t1_from": None, "t2_from": None, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 8, "t2": 9, "t1_from": None, "t2_from": None, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": None, "t2": None, "t1_from": {"w": 1}, "t2_from": {"w": 2}, "w": None, "l": None, "p": 1},
        {"r": 2, "m": 4, "t1": None, "t2": None, "t1_from": {"l": 1}, "t2_from": {"l": 2}, "w": None, "l": None, "p": 3},
    ]


def _render(**kw):
    kw.setdefault("seed_map", SEEDS)
    kw.setdefault("team_meta", META)
    kw.setdefault("playoff_week_start", 15)
    return playoff_bracket(_winners(), NAMES, {}, **kw)


def _first_col(html):
    start = html.index("<div class='pb-col'>")
    end = html.index("<div class='pb-conn'>", start)
    return html[start:end]


def test_seeds_records_and_pf_render():
    html = _render()
    for seed in ("1", "2", "3", "4", "5", "6"):
        assert f"pb-seed'>{seed}<" in html or f"pb-seed top'>{seed}<" in html
    assert "5-1 &middot; 998.9 PF" in html
    assert "3-3 &middot; 795.6 PF" in html


def test_round1_has_two_matches_and_no_bye_team():
    html = _render()
    r1 = _first_col(html)
    assert r1.count("<div class='pb-match") == 2
    # The bye teams (seeds 1 and 2) must not appear as Round 1 rows.
    assert "Caleb's Casting Couch" not in r1
    assert "Pittsburgh Pilots" not in r1
    # BYE exists only as a pill in the two semifinal heads.
    assert html.count("pb-hb") == 2


def test_winner_of_slots_never_slash_join():
    html = _render()
    assert "Winner of Game 1" in html
    assert "Winner of Game 2" in html
    assert "#4 Nunky Figgas or #5 Never (Jamar) Chase a Ho!" in html
    names = list(NAMES.values())
    for a in names:
        for b in names:
            if a != b:
                assert f"{a}/{b}" not in html
                assert f"{a} /{b}" not in html


def test_placement_games_render_in_strip_not_as_cards():
    html = _render(losers_bracket=_losers())
    assert "3rd Place" in html
    assert "5th Place" in html
    # Strip orders by placement number, not bracket order.
    assert html.index("3rd Place") < html.index("5th Place")
    # 5 main-tree winners matches + 3 losers matches are cards; the two
    # placement games live in the strip only.
    assert html.count("<div class='pb-match") == 8
    assert "Loser of Semifinal 1" in html


def test_placement_strip_suppressed_when_asked():
    """show_placement=False is the Recap / Weekly Wrapped render
    (Kaedon, 2026-12-15: lose the 3rd and 5th place stuff on those
    surfaces). Both trees render exactly as default -- same cards,
    Toilet Bowl included -- only the placement strips are gone.
    History never passes the flag and keeps the strip (test above)."""
    html = playoff_bracket(
        _winners(), NAMES, {}, seed_map=SEEDS, team_meta=META,
        playoff_week_start=15, losers_bracket=_sleeper_losers(),
        show_placement=False)
    assert "pb-places" not in html
    assert "3rd Place" not in html
    assert "5th Place" not in html
    assert "Placement Game" not in html
    # 5 main-tree winners matches + 3 main-tree losers matches.
    assert html.count("<div class='pb-match") == 8
    assert "Toilet Bowl" in html
    assert "Winner of Game 1" in html


def test_toilet_bowl_renders_only_with_losers_bracket():
    html = _render(losers_bracket=_losers())
    assert "Toilet Bowl" in html
    assert "Toilet Bowl Champ" in html
    assert "Make Kamaraca Great Again" in html
    assert "4 teams that missed the playoffs" in html

    html = _render()
    assert "Toilet Bowl" not in html


def test_toilet_bowl_scores_come_from_losers_map_not_winners():
    """Match ids are numbered per bracket: winners m=1/m=2 and losers
    m=1/m=2 are different games. The losers tree must read its own
    score map; sharing the winners map stamped the winners scores
    (144.16/165.04, 122.44/74.48 in Blackedraw) onto the Toilet Bowl
    games with the same ids."""
    winners_scores = {
        1: {"t1_score": 144.16, "t2_score": 165.04},
        2: {"t1_score": 122.44, "t2_score": 74.48},
    }
    losers_scores = {
        1: {"t1_score": 101.10, "t2_score": 88.20},
        2: {"t1_score": 77.70, "t2_score": 66.60},
    }
    html = _render(losers_bracket=_losers(), match_scores=winners_scores,
                   losers_match_scores=losers_scores)
    toilet = html.split("Toilet Bowl", 1)[1]
    for v in ("101.10", "88.20", "77.70", "66.60"):
        assert v in toilet
    for v in ("144.16", "165.04", "122.44", "74.48"):
        assert v not in toilet
    # The winners tree still shows its own scores.
    assert "144.16" in html.split("Toilet Bowl", 1)[0]


def test_toilet_bowl_scoreless_without_losers_map():
    """No losers score map: the Toilet Bowl renders scoreless rather
    than falling back to the winners scores for the same match ids."""
    winners_scores = {
        1: {"t1_score": 144.16, "t2_score": 165.04},
        2: {"t1_score": 122.44, "t2_score": 74.48},
    }
    html = _render(losers_bracket=_losers(), match_scores=winners_scores)
    toilet = html.split("Toilet Bowl", 1)[1]
    for v in ("144.16", "165.04", "122.44", "74.48"):
        assert v not in toilet


def test_champion_slot_tbd_then_team_name():
    html = _render()
    champ = html.split("<div class='pb-champ'>")[1].split("</div></div>")[0]
    assert "Champion" in champ
    assert "TBD" in champ

    wb = _winners()
    wb[-2]["w"] = 1  # championship decided (m=6)
    html = playoff_bracket(wb, NAMES, {}, seed_map=SEEDS, team_meta=META,
                           playoff_week_start=15)
    champ = html.split("<div class='pb-champ'>")[1].split("</div></div>")[0]
    assert "Caleb's Casting Couch" in champ


def test_empty_bracket_returns_po_empty():
    out = playoff_bracket([], NAMES, {})
    assert out.startswith("<div class='po-empty'>")
    out = playoff_bracket([{"r": None}], NAMES, {})
    assert out.startswith("<div class='po-empty'>")


def test_scores_render_with_str_match_keys():
    scores = {"3": {"t1_score": 121.5, "t2_score": None}}
    html = _render(match_scores=scores)
    assert "121.50" in html


def _row_chunk(html, team_name):
    """The pb-trow chunk carrying the given team's row."""
    for chunk in html.split("<div class='pb-trow"):
        if f"data-team-name='{team_name}'" in chunk:
            return chunk
    raise AssertionError(f"no row for {team_name}")


def test_live_match_marks_leader_trailer_and_dot():
    # Round 1 Game 1 (m=1): #3 Little Dike 84.62 vs #6 Hit the (Sa)Quon
    # 91.34, no winner recorded yet: the match is live.
    scores = {1: {"t1_score": 84.62, "t2_score": 91.34}}
    html = _render(match_scores=scores)
    lead = _row_chunk(html, "Hit the (Sa)Quon")
    trail = _row_chunk(html, "Little Dike")
    assert "pb-trow--lead" in lead
    assert "pb-trow--trail" in trail
    assert "pb-live-dot" in lead and "pb-live-dot" in trail
    assert "91.34" in lead and "84.62" in trail
    # No winner/loser treatment on a live match.
    assert "pb-trow--winner" not in lead
    assert "pb-trow--loser" not in trail


def test_decided_match_has_no_live_marks():
    wb = _winners()
    wb[0]["w"] = 6
    wb[0]["l"] = 3
    scores = {1: {"t1_score": 84.62, "t2_score": 91.34}}
    html = playoff_bracket(wb, NAMES, {}, seed_map=SEEDS, team_meta=META,
                           playoff_week_start=15, match_scores=scores)
    win = _row_chunk(html, "Hit the (Sa)Quon")
    assert "pb-trow--winner" in win
    assert "pb-live-dot" not in win
    assert "pb-trow--lead" not in win


def test_tied_live_match_dots_without_lead_or_trail():
    scores = {2: {"t1_score": 50.0, "t2_score": 50.0}}
    html = _render(match_scores=scores)
    row = _row_chunk(html, "Nunky Figgas")
    assert "pb-live-dot" in row
    assert "pb-trow--lead" not in row
    assert "pb-trow--trail" not in row


def test_phone_tiles_compact_geometry_and_live_score_css():
    import pathlib
    import re
    css = pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "static", "dashboard.css").read_text()
    phone = css[css.index(".pb-mtree { display: none; }"):]
    phone = phone[:phone.index("/* Big-moment build-in")]
    trow = re.search(r"\.pb-mtree \.pb-trow \{([^}]*)\}", phone).group(1)
    assert "height: 88px" in trow
    # Score sits on the seed-pill line (margin-left auto in the tile
    # rules), leader bold navy via the accent, trailer muted, live dot
    # styled. All scoped to the phone tree.
    assert ".pb-mtree .pb-trow--trail .pb-tscore" in phone
    assert ".pb-mtree .pb-live-dot" in phone
    score = re.search(r"\.pb-mtree \.pb-tscore \{([^}]*)\}", phone).group(1)
    assert "margin-left: auto" in score
    # Desktop tree keeps its plain score rule (no live-dot styling
    # anywhere outside the phone tile block).
    assert css.count(".pb-live-dot") == 1


def test_history_shape_single_match_no_seeds():
    """History page call: positional, scores only, no seed_map/team_meta."""
    wb = [{"r": 1, "m": 1, "t1": 1, "t2": 2, "w": 1, "l": 2, "p": 1}]
    html = playoff_bracket(
        wb, {"1": "Team A", "2": "Team B"}, {},
        match_scores={1: {"t1_score": 120.5, "t2_score": 105.3}},
    )
    assert "Team A" in html and "Team B" in html
    assert "120.50" in html and "105.30" in html
    assert "pb-seed'>" not in html
    assert "pb-trow--winner" in html


def test_connectors_carry_non_scaling_stroke():
    html = _render()
    assert "non-scaling-stroke" in html
    assert "stroke: #c9d6e3" not in html  # stroke lives in the CSS block


# ---------------------------------------------------------- build_full_bracket

def _pairs(games, r):
    return [(g["t1"], g["t2"]) for g in games if g["r"] == r]


def test_build_full_bracket_field4():
    games = build_full_bracket([11, 22, 33, 44])
    assert _pairs(games, 1) == [(11, 44), (22, 33)]
    fin = [g for g in games if g["r"] == 2]
    assert len(fin) == 1
    assert fin[0]["t1_from"] == {"w": 1}
    assert fin[0]["t2_from"] == {"w": 2}


def test_build_full_bracket_field6():
    games = build_full_bracket([1, 2, 3, 4, 5, 6])
    assert sorted(_pairs(games, 1)) == [(3, 6), (4, 5)]
    g45 = next(g for g in games if (g["t1"], g["t2"]) == (4, 5))
    g36 = next(g for g in games if (g["t1"], g["t2"]) == (3, 6))
    semis = [g for g in games if g["r"] == 2]
    assert len(semis) == 2
    assert semis[0]["t1"] == 1 and semis[0]["t2_from"] == {"w": g45["m"]}
    assert semis[1]["t1"] == 2 and semis[1]["t2_from"] == {"w": g36["m"]}
    fin = [g for g in games if g["r"] == 3]
    assert len(fin) == 1
    assert fin[0]["t1_from"] == {"w": semis[0]["m"]}
    assert fin[0]["t2_from"] == {"w": semis[1]["m"]}


def test_build_full_bracket_field5():
    games = build_full_bracket([1, 2, 3, 4, 5])
    assert _pairs(games, 1) == [(4, 5)]
    semis = [g for g in games if g["r"] == 2]
    assert len(semis) == 2
    assert semis[0]["t1"] == 1 and semis[0]["t2_from"] == {"w": 1}
    assert (semis[1]["t1"], semis[1]["t2"]) == (2, 3)


def test_build_full_bracket_too_small():
    assert build_full_bracket([]) == []
    assert build_full_bracket([1]) == []


def test_sleeper_losers_verbiage_loser_advances():
    # Sleeper records the points-loser as the advancer: winner-link slots
    # in the toilet tree must read "Loser of", and the loser-fed
    # placement game reads "Winner of".
    html = _render(losers_bracket=_sleeper_losers(), loser_advances=True)
    assert "Loser of Game 1" in html
    assert "Loser of Game 2" in html
    strip = html.split("pb-places", 1)[1]
    assert "Winner of Game 1" in strip
    assert "Winner of Game 2" in strip


def test_losers_verbiage_default_winner_advances():
    html = _render(losers_bracket=_sleeper_losers())
    toilet = html.split("Toilet Bowl", 1)[1]
    assert "Winner of Game 1" in toilet.split("pb-places")[0]
    strip = toilet.split("pb-places", 1)[1]
    assert "Loser of Game 1" in strip


def test_desktop_names_wrap_not_truncate():
    import pathlib
    import re
    css = pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "static", "dashboard.css").read_text()
    base = re.search(r"\.pb-tname \{([^}]*)\}", css).group(1)
    assert "white-space: normal" in base
    assert "nowrap" not in base
    assert "text-overflow: ellipsis" not in base
    # Equal-height matches are a base rule now, not phone-only, so a
    # wrapped name never shifts a connector center.
    assert css.count(".pb-col .pb-match {") == 1


def test_projected_six_team_picture_counts_full_field():
    # Regression (Fleaflicker/MFL): the projected bracket used to contain
    # only the first round (3v6, 4v5), so the ctx line counted the bye-less
    # first-round teams and read "4 playoff teams" for a 6-team field, and
    # the lone round was labelled "Finals".
    bracket = derive_or_project_bracket(
        matchups_by_week={},
        playoff_week_start=15,
        seed_roster_ids=list(range(1, 11)),
        playoff_teams=6,
    )
    html = playoff_bracket(bracket, NAMES, {}, seed_map=SEEDS,
                           team_meta=META, playoff_week_start=15)
    assert "6 playoff teams" in html
    assert "Top 2 get a bye" in html
    for rid in ("1", "2", "3", "4", "5", "6"):
        assert NAMES[rid] in html
    assert "Semifinals" in html
    assert "Finals" in html
    # The first round is not the Finals: three round heads, Finals last.
    heads = html.split("pb-head-rd'>")[1:]
    labels = [h.split("<")[0] for h in heads]
    assert labels[-1] == "Finals"
    assert labels[0] != "Finals"


META_X = {str(i): {"record": "9-3", "pf": 1500.0} for i in range(1, 11)}


def _pills_by_name(html):
    import re
    out = {}
    for chunk in re.split(r"<div class='pb-trow[^']*'>", html)[1:]:
        seed = re.search(r"pb-seed[^']*'>(\d+)<", chunk)
        name = re.search(r"data-team-name='([^']+)'", chunk)
        if seed and name:
            out[name.group(1)] = int(seed.group(1))
    return out


def test_platform_field_renumbered_when_seed_map_disagrees_at_cutline():
    # Blackedraw 2026, live Sleeper shape: Sleeper seeds its field on PF
    # (Make Kamaraca, 4 wins / 1693 PF, is its 6 seed), while the site's
    # standings seed map breaks the 4-win tie on division record and
    # numbers Make 7th, Hit the (Sa)Quon 6th. The Picture renders
    # Sleeper's field, so the display seeds must renumber over that
    # field: Make shows 6 (vs the 3 seed), and Hit — first team out —
    # shows 7 in the Toilet Bowl instead of a duplicate 6.
    names = {
        "1": "Calebs Casting Couch", "2": "Pittsburgh Pilots",
        "3": "Hit the (Sa)Quon", "4": "Jeremiah pls save us",
        "5": "Make Kamaraca Great Again", "6": "Never (Jamar) Chase a Ho!",
        "7": "I love Riley", "8": "Trustfund QBs", "9": "Veiny Oilers",
        "10": "Nunky Figgas",
    }
    site_seeds = {"7": 1, "2": 2, "1": 3, "10": 4, "8": 5,
                  "3": 6, "5": 7, "9": 8, "4": 9, "6": 10}
    wb = [
        {"r": 1, "m": 1, "t1": 10, "t2": 8, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 5, "t2": 1, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 7, "t2": None, "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 2, "m": 5, "t1": None, "t2": None, "t1_from": {"l": 1}, "t2_from": {"l": 2}, "w": None, "l": None, "p": 5},
        {"r": 3, "m": 6, "t1": None, "t2": None, "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None, "p": 1},
        {"r": 3, "m": 7, "t1": None, "t2": None, "t1_from": {"l": 3}, "t2_from": {"l": 4}, "w": None, "l": None, "p": 3},
    ]
    lb = [
        {"r": 1, "m": 1, "t1": 4, "t2": 9, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 6, "t2": 3, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": None, "t2": None, "t1_from": {"w": 1}, "t2_from": {"w": 2}, "w": None, "l": None, "p": 1},
        {"r": 2, "m": 4, "t1": None, "t2": None, "t1_from": {"l": 1}, "t2_from": {"l": 2}, "w": None, "l": None, "p": 3},
    ]
    html = playoff_bracket(wb, names, {}, seed_map=site_seeds,
                           losers_bracket=lb, team_meta=META_X,
                           playoff_week_start=15, loser_advances=True)
    winners_html, _, losers_html = html.partition("pb-tb'")
    wp = _pills_by_name(winners_html)
    assert wp == {
        "I love Riley": 1, "Pittsburgh Pilots": 2,
        "Calebs Casting Couch": 3, "Nunky Figgas": 4,
        "Trustfund QBs": 5, "Make Kamaraca Great Again": 6,
    }
    lp = _pills_by_name(losers_html)
    assert lp["Hit the (Sa)Quon"] == 7
    # No seed repeats across the two trees.
    assert not set(wp.values()) & set(lp.values())


def test_division_winner_with_worse_record_gets_seed_and_bye():
    # Division league: the Division B winner is 5-5, worse than three
    # Division A teams, but division winners seed ahead of wild cards —
    # he takes seed 2 and a bye, and the Round 1 pairings follow the
    # division-adjusted seeds (3v6, 4v5), not flat wins/PF order (which
    # would seed him 5th, give the second bye to the 8-2 team, and pair
    # 3v6 / 4v5 with him playing in Round 1).
    from utils.standings import assign_playoff_seeds
    teams = [
        {"wins": 9, "ties": 0, "pf": 1500.0, "pa": 900.0, "division": 1, "div_record": (4, 0, 0)},
        {"wins": 8, "ties": 0, "pf": 1400.0, "pa": 900.0, "division": 1, "div_record": (3, 1, 0)},
        {"wins": 7, "ties": 0, "pf": 1300.0, "pa": 900.0, "division": 1, "div_record": (2, 2, 0)},
        {"wins": 6, "ties": 0, "pf": 1200.0, "pa": 900.0, "division": 1, "div_record": (1, 3, 0)},
        {"wins": 5, "ties": 0, "pf": 1100.0, "pa": 900.0, "division": 2, "div_record": (4, 0, 0)},
        {"wins": 4, "ties": 0, "pf": 1000.0, "pa": 900.0, "division": 2, "div_record": (2, 2, 0)},
        {"wins": 3, "ties": 0, "pf": 900.0, "pa": 900.0, "division": 2, "div_record": (1, 3, 0)},
        {"wins": 2, "ties": 0, "pf": 800.0, "pa": 900.0, "division": 2, "div_record": (0, 4, 0)},
    ]
    seeds = assign_playoff_seeds(teams)
    assert seeds == [1, 3, 4, 5, 2, 6, 7, 8]
    names = {str(i): f"Team {i}" for i in range(1, 9)}
    field = [str(i) for i in sorted(range(1, 9), key=lambda i: seeds[i - 1])[:6]]
    assert field == ["1", "5", "2", "3", "4", "6"]
    bracket = build_full_bracket([int(r) for r in field])
    r1 = sorted((g["t1"], g["t2"]) for g in bracket if g["r"] == 1)
    assert r1 == [(2, 6), (3, 4)]
    seed_map = {str(i): seeds[i - 1] for i in range(1, 9)}
    html = playoff_bracket(bracket, names, {}, seed_map=seed_map,
                           team_meta=META_X, playoff_week_start=15)
    pills = _pills_by_name(html)
    assert pills["Team 5"] == 2
    assert pills["Team 2"] == 3
    # The 5-5 division winner is not in Round 1 (he has the bye).
    assert "Team 5" not in _first_col(html)
    assert "Top 2 get a bye" in html


def test_no_score_dash_on_projected_bracket():
    # No match_scores at all (the standings caller never passes any):
    # rows must not carry the placeholder dash in their corner.
    html = _render()
    assert "&ndash;" not in html
    assert "pb-tscore" not in html
    # A scored match whose other side has no score yet keeps the dash.
    html = _render(match_scores={"1": {"t1_score": 100.0, "t2_score": None}})
    assert "100.00" in html
    assert "&ndash;" in html


def test_mobile_box_names_wrap_whole():
    import pathlib
    import re
    css = pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "static", "dashboard.css").read_text()
    box_name = re.search(
        r"\.pb-mtree \.pb-tname \{([^}]*)\}", css).group(1)
    # break-word, not anywhere: anywhere split normal words mid-word at
    # phone widths ("Pittsburg / h Pilots", "Trustfun / d QBs") when the
    # seed + word narrowly missed the line. break-word wraps the word
    # whole to its own line and only splits a word longer than the full
    # line, so names never overflow and never break mid-word.
    assert "overflow-wrap: break-word" in box_name
    assert "anywhere" not in box_name
    # The phone tree is hidden on desktop and swapped in on phones.
    assert ".pb-mtree { display: none; }" in css
    assert ".pb-scroll:has(+ .pb-mtree) { display: none; }" in css


def test_mobile_tree_structure():
    html = _render()
    assert "pb-mtree" in html
    # Bye teams get their own BYE box in the round before they enter.
    assert "pb-mpair--bye" in html
    assert "pb-mbye" in html
    # The finals pair carries the championship label; there is no
    # fourth champion column in the phone tree.
    assert "pb-mchamp" in html
    assert "Championship" in html
    mtree = html[html.index("pb-mtree"):]
    assert "pb-mcol" in mtree
    assert "pb-col--champ" not in mtree


def test_desktop_subs_wrap_not_truncate():
    # Regression (Kaedon screenshot, 2026-12-08): every record + PF sub
    # ellipsized mid-number ("10-3 · 1,999....") and the Finals TBD subs
    # cut team names ("Pittsburgh Pi..."). Subs wrap whole on desktop
    # like team names do; the phone rule alone did not cover this width.
    import pathlib
    import re
    css = pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "static", "dashboard.css").read_text()
    base = re.search(r"\.pb-tsub \{([^}]*)\}", css).group(1)
    assert "white-space: normal" in base
    assert "nowrap" not in base
    assert "text-overflow: ellipsis" not in base


def test_match_head_week_never_collides_or_splits():
    # Same screenshot: the Finals head read "CHAMPIONSHIPWEEK 17" with
    # the week split over two lines. The head needs a real gap and the
    # week label must stay on one line at full width.
    import pathlib
    import re
    css = pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "static", "dashboard.css").read_text()
    head = re.search(r"\.pb-mhead \{([^}]*)\}", css).group(1)
    assert "gap:" in head
    wk = re.search(r"\.pb-wk \{([^}]*)\}", css).group(1)
    assert "white-space: nowrap" in wk
    right = re.search(r"\.pb-mright \{([^}]*)\}", css).group(1)
    assert "flex-shrink: 0" in right


def test_single_match_and_champ_boxes_do_not_stretch_full_height():
    # Kaedon, 2026-12-08: the bracket boxes don't look good. The Finals
    # card and the Champion box were flex-stretched to the full column
    # height, so both rendered as tall, mostly empty slabs with the
    # content floating in the middle. A lone match keeps its natural
    # height centered in its column (its center stays at 50%, where the
    # connector formula puts the destination line), and the Champion
    # box takes a min-height instead of the full column.
    import pathlib
    import re
    css = pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "static", "dashboard.css").read_text()
    lone = re.search(r"\.pb-col \.pb-match:only-child \{([^}]*)\}", css)
    assert lone is not None
    assert "flex: 0 1 auto" in lone.group(1)
    champ = re.search(r"\.pb-champ \{([^}]*)\}", css).group(1)
    assert "flex: 1;" not in champ
    assert "min-height:" in champ


def test_mobile_tree_gate_by_round_count():
    # 3-round winners bracket gets the phone box tree; a 4-round
    # (16-team) bracket gets the dense variant; a 5-round bracket
    # keeps the scrolling tree on phones.
    assert "pb-mtree" in _render()
    assert "pb-mtree--dense" not in _render()
    big = build_full_bracket([str(i) for i in range(1, 17)])
    names = {str(i): f"Team {i}" for i in range(1, 17)}
    html = playoff_bracket(big, names, {}, seed_map={str(i): i for i in range(1, 17)})
    assert "pb-mtree--dense" in html
    huge = build_full_bracket([str(i) for i in range(1, 33)])
    names32 = {str(i): f"Team {i}" for i in range(1, 33)}
    html32 = playoff_bracket(huge, names32, {},
                             seed_map={str(i): i for i in range(1, 33)})
    assert "pb-mtree" not in html32
    # Week labels ride along in the heads for the phone layout.
    assert "pb-head-wk'>Week 15<" in _render()
