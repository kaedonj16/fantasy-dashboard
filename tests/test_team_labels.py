"""Team value labels: gate verdicts against the validated prototype
fixtures (four real leagues, v4-final labels), synthetic precedence
checks, definition hygiene, and the Teams page display hooks."""
import json
from pathlib import Path

import pytest

from dashboard_services.team_labels import (
    TEAM_LABEL_DEFINITIONS,
    compute_team_labels,
)

FIX = Path(__file__).parent / "fixtures" / "team_labels"
LEAGUES = ("blackedraw", "league_of_greatness", "blitz", "kc_fantasy_yearly")


def _run(key):
    fx = json.loads((FIX / f"{key}.json").read_text())
    out = compute_team_labels(
        fx["teams"], league_kind=fx["league_kind"],
        roster_positions=fx["roster_positions"],
        pick_values=fx["pick_values"])
    return fx, out


def _by_name(fx, out):
    return {t["name"]: out[t["roster_id"]] for t in fx["teams"]}


def _find(got, name):
    """Fixture team names come from Sleeper verbatim (curly apostrophes,
    occasional trailing space); match on the normalized name."""
    norm = lambda s: s.strip().replace("’", "'")  # noqa: E731
    for key, val in got.items():
        if norm(key) == norm(name):
            return val
    raise KeyError(name)


@pytest.mark.parametrize("key", LEAGUES)
def test_fixture_league_reproduces_prototype_labels(key):
    fx, out = _run(key)
    expected = json.loads((FIX / f"{key}_expected.json").read_text())
    got = _by_name(fx, out)
    assert set(got) == set(expected)
    for name, exp in expected.items():
        assert got[name]["primary"] == exp["primary"], f"{key} {name} primary"
        assert got[name]["traits"] == exp["traits"], f"{key} {name} traits"
        assert got[name]["trait"] == exp["trait"], f"{key} {name} displayed trait"


def test_blackedraw_named_verdicts():
    fx, out = _run("blackedraw")
    got = _by_name(fx, out)
    caleb = _find(got, "Caleb's Casting Couch")
    assert caleb["primary"] == "Contender"
    assert caleb["trait"] == "Loaded Bench"
    # The pick layer removed Jeremiah's Dead Weight: 26.5% of his assets
    # are picks, which blocks the trait; the primary stays Rebuilder.
    jeremiah = _find(got, "Jeremiah pls save us")
    assert jeremiah["primary"] == "Rebuilder"
    assert jeremiah["traits"] == []
    assert _find(got, "Veiny Oilers")["primary"] == "Rebuilder"
    assert _find(got, "Hit the (Sa)Quon")["primary"] == "Aging Core"
    assert _find(got, "Never (Jamar) Chase a Ho!")["primary"] == "Top-Heavy"


def test_trait_gates_are_all_reachable_and_cliff_stays_a_minority():
    """Trait audit 2026-12-14: the original gates displayed Cliff Risk
    on half a league, cancelled Hollow Value on a backed-count tie,
    and made Dead Weight unreachable in all 38 fixture teams. Pin the
    fixed behaviour as distributions, not name patches."""
    from collections import Counter
    displayed = Counter()
    listed = Counter()
    for key in LEAGUES:
        fx, out = _run(key)
        per_league = Counter()
        for res in out.values():
            listed.update(res["traits"])
            if res["trait"]:
                displayed[res["trait"]] += 1
                per_league[res["trait"]] += 1
        # Cliff Risk is a risk signal: never more than 3 displayed in
        # a league of 8-10 (the league-relative leg caps it).
        assert per_league["Cliff Risk"] <= 3, key
    # Every trait is reachable somewhere in the 38 real rosters, both
    # as a qualifying trait and as the displayed one.
    for trait in ("Cliff Risk", "Hollow Value", "Dead Weight", "Loaded Bench"):
        assert listed[trait] >= 1, trait
        assert displayed[trait] >= 1, trait
    assert displayed["Cliff Risk"] < 12  # was 12 of 38 displayed


def test_trait_gate_panel_verdicts():
    """The guessable panel from the 2026-12-14 audit: each trait has
    an expected member and an expected non-member in the fixtures."""
    fx, out = _run("blackedraw")
    got = _by_name(fx, out)
    # Hollow Value member: Nunky holds Blackedraw's highest hollow
    # share (9.5%, 3 players); the old backed-count tie (3 vs 3)
    # cancelled it. Non-member: Caleb (one hollow player, 2.7%).
    nunky = _find(got, "Nunky Figgas")
    assert nunky["trait"] == "Hollow Value"
    caleb = _find(got, "Caleb's Casting Couch")
    assert "Hollow Value" not in caleb["traits"]
    # Cliff Risk non-member: Caleb carries zero cliff value.
    assert "Cliff Risk" not in caleb["traits"]
    # Loaded Bench member: Caleb, 35.4% of value off his best lineup.
    assert caleb["trait"] == "Loaded Bench"

    fx, out = _run("league_of_greatness")
    got = _by_name(fx, out)
    # Dead Weight members: Lisan Al Caleb (fringe 15.7% of roster
    # value, 7 fringe players) and Kirk Patullos (9.8%, 9 unvalued).
    assert _find(got, "Lisan Al Caleb")["trait"] == "Dead Weight"
    assert "Dead Weight" in _find(got, "Kirk Patullos")["traits"]
    # Cliff Risk member: the foolies, the league's highest cliff
    # share (29.2%, 5 players).
    assert _find(got, "the foolies")["trait"] == "Cliff Risk"
    # Pick stash still offsets Dead Weight: Rebuild from Hell holds
    # the league's second-highest fringe share but 37% of his assets
    # are picks, so the trait stays off.
    assert "Dead Weight" not in _find(got, "Rebuild from Hell")["traits"]


def test_keeper_variant_verdicts():
    fx, out = _run("blitz")
    got = _by_name(fx, out)
    # Keeper-core lens: jpayneman's top-5 is majority elite-certified,
    # so he is a Contender even though the whole-roster gates read a
    # young declining roster (he was Fading Core without the lens).
    assert _find(got, "jpayneman")["primary"] == "Contender"
    assert _find(got, "jpayneman")["trait"] == "Cliff Risk"
    # Young Core is the keeper presentation of Rebuilder, same evidence;
    # DirtyBird56 does NOT pass the lens (PF percentile under the floor).
    assert _find(got, "DirtyBird56")["primary"] == "Young Core"


def test_fading_core_residual_verdict():
    fx, out = _run("league_of_greatness")
    got = _by_name(fx, out)
    # Young roster, declining value: no v2 gate fires, Fading Core does.
    assert _find(got, "I Chase Brown Kids")["primary"] == "Fading Core"
    # The pick layer makes both LoG rebuilders legible.
    assert _find(got, "Rebuild from Hell")["primary"] == "Rebuilder"
    assert _find(got, "Butter Boys")["primary"] == "Rebuilder"


def _player(value, primary, age=25.0, trait=None, position="WR"):
    return {"value": value, "position": position, "age": age,
            "primary": primary, "trait": trait}


def _filler(name, rid, pf):
    return {"roster_id": rid, "name": name, "wins": 9, "pf": pf,
            "roster_count": 2, "picks": [],
            "players": [_player(800, "Blue Chip", age=28.0),
                        _player(200, "Win-Now Vet", age=30.0)]}


def _young_declining(rid, pf):
    return {"roster_id": rid, "name": "YoungDeclining", "wins": 3, "pf": pf,
            "roster_count": 3, "picks": [],
            "players": [_player(500, "Next Wave", age=22.0),
                        _player(300, "Fading Asset", age=24.0),
                        _player(200, "Steady Piece", age=26.0)]}


def _filler_mid(name, rid, pf):
    """Filler whose mid share ties the subject's, so the Deep Roster
    main path (mid percentile) cannot fire on percentile alone."""
    # Legacy stored name on purpose: pre-rename "Cornerstone" rows
    # must still count as elite_cert/top_priced during the transition.
    return {"roster_id": rid, "name": name, "wins": 9, "pf": pf,
            "roster_count": 2, "picks": [],
            "players": [_player(800, "Cornerstone", age=28.0),
                        _player(200, "Steady Piece", age=30.0)]}


def test_fading_core_yields_to_rebuilder():
    # Same young + declining composition: with a low PF the Rebuilder
    # tier path fires first; Fading Core is residual precedence only.
    teams = [_young_declining(1, 1000.0), _filler_mid("F1", 2, 2000.0),
             _filler_mid("F2", 3, 2100.0), _filler_mid("F3", 4, 2200.0)]
    out = compute_team_labels(teams, league_kind="dynasty",
                              roster_positions=["QB", "RB", "WR", "TE", "FLEX"])
    assert out[1]["primary"] == "Rebuilder"
    # With the league's best PF both Rebuilder paths close (PF legs),
    # and the identical composition lands on Fading Core instead.
    teams[0] = _young_declining(1, 3000.0)
    out = compute_team_labels(teams, league_kind="dynasty",
                              roster_positions=["QB", "RB", "WR", "TE", "FLEX"])
    assert out[1]["primary"] == "Fading Core"


def test_rebuilder_win_now_cap_is_eight_percent():
    capped = _young_declining(1, 1000.0)
    capped["players"] = [
        _player(500, "Next Wave", age=22.0),
        _player(300, "Fading Asset", age=24.0),
        _player(110, "Steady Piece", age=26.0),
        _player(90, "Bridge", age=29.0),  # win-now share 9% > 8% cap
    ]
    capped["roster_count"] = 4
    teams = [capped, _filler("F1", 2, 2000.0), _filler("F2", 3, 2100.0),
             _filler("F3", 4, 2200.0)]
    out = compute_team_labels(teams, league_kind="dynasty",
                              roster_positions=["QB", "RB", "WR", "TE", "FLEX"])
    assert out[1]["primary"] != "Rebuilder"


def test_keeper_rename_only_in_keeper_leagues():
    teams = [_young_declining(1, 1000.0), _filler("F1", 2, 2000.0),
             _filler("F2", 3, 2100.0), _filler("F3", 4, 2200.0)]
    rp = ["QB", "RB", "WR", "TE", "FLEX"]
    dyn = compute_team_labels(teams, league_kind="dynasty", roster_positions=rp)
    keep = compute_team_labels(teams, league_kind="keeper", roster_positions=rp)
    assert dyn[1]["primary"] == "Rebuilder"
    assert keep[1]["primary"] == "Young Core"


def test_popover_stats_shape_and_caleb():
    fx, out = _run("blackedraw")
    got = _by_name(fx, out)
    for res in got.values():
        assert 2 <= len(res["stats"]) <= 3
        for s in res["stats"]:
            assert s["label"] and s["value"]
    caleb_stats = {s["label"]: s["value"]
                   for s in _find(got, "Caleb's Casting Couch")["stats"]}
    assert "Elite value" in caleb_stats
    assert "Declining value" in caleb_stats
    assert "Bench value" in caleb_stats  # the displayed trait's measure


def test_definitions_cover_exactly_the_label_set():
    assert set(TEAM_LABEL_DEFINITIONS) == {
        "Contender", "Win-Now Window", "Rebuilder", "Young Core",
        "Deep Roster", "Top-Heavy", "Aging Core", "Fading Core",
        "Middle Pack", "Cliff Risk", "Hollow Value", "Dead Weight",
        "Loaded Bench",
    }
    for name, text in TEAM_LABEL_DEFINITIONS.items():
        assert "—" not in text, name  # no em dashes in UI copy
        assert " will " not in text.lower(), name  # descriptive, no prediction
        assert len(text) <= 120, name


def _read(rel):
    return (Path(__file__).parent.parent / rel).read_text()


def test_display_hooks_present():
    page = _read("dashboard_services/pages/teams_page.py")
    assert "compute_team_labels" in page
    assert "tsc-tl-group" in page and "tsc-tl-name" in page
    assert "teamsLabelData" in page and "teamLabelPop" in page
    # The legend section is built from the shared definition map.
    assert "_team_label_legend_html" in page
    assert "TEAM_LABEL_DEFINITIONS" in page

    js = _read("static/teams.js")
    assert "wireTeamLabels" in js
    assert "teamsLabelData" in js and "teamLabelPop" in js
    assert "tsc-tl-name" in js

    css = _read("static/dashboard.css")
    assert ".tsc-tl-group" in css and ".tsc-tl-name" in css
    assert ".tsc-tl-pop" in css
    # No pill radius anywhere near the new rules (standing ban).
    assert "border-radius: 999px" not in css


def test_trait_renders_in_line_after_the_window_word():
    """The window is the card's only primary label (Kaedon,
    2026-12-21): the .tsc-status row reads dot + window word first,
    and the team-label trait follows as the secondary tag. The
    team-label primary never renders on the card, so the two
    classifiers cannot contradict each other in the row again."""
    page = _read("dashboard_services/pages/teams_page.py")
    assert "tsc-tl-line" not in page
    # The trait group is interpolated AFTER the window word.
    assert "</span>{_status_label}{_tl_inline}" in page
    # Only the trait is rendered from the team-label result.
    assert "_tl.get(\"trait\")" in page
    assert "_tl['primary']" not in page and '_tl.get("primary")' not in page
    # The popover payload ships the trait and its own stats only.
    assert '"trait": _lab.get("trait")' in page
    assert '"stats": _lab.get("trait_stats") or []' in page
    assert '"primary": _lab.get("primary")' not in page
    css = _read("static/dashboard.css")
    assert ".tsc-tl-line" not in css
    assert ".tsc-tl-group" in css and ".tsc-tl-div" not in css


def test_trait_stats_carry_the_trait_measure_and_pf_rank():
    """trait_stats is the popover content for the trait-only card:
    the trait's own measure plus the points-for rank, nothing from
    the (undisplayed) primary's gates."""
    for key in LEAGUES:
        _fx, got = _run(key)
        for res in got.values():
            if not res["trait"]:
                assert res["trait_stats"] == []
                continue
            labels = [s["label"] for s in res["trait_stats"]]
            assert labels[-1] == "Points-for rank", (key, labels)
            assert len(labels) == 2, (key, labels)


def test_shape_pills_no_longer_render_on_team_cards():
    """The old roster-shape pills (TOP-HEAVY / DEEP / PICK-LOADED /
    CLIFF RISK) are gone from the team cards: the label system carries
    those concepts now (Kaedon, 2026-12-13). The dot + window word
    stays in the tag row; the grade's roster_shape computation itself
    is untouched (other surfaces still consume it)."""
    page = _read("dashboard_services/pages/teams_page.py")
    assert "_shape_tag" not in page
    assert "tsc-shape" not in page
    # The tag row still renders the window word after the dot.
    assert "{_status_label}" in page
    css = _read("static/dashboard.css")
    assert ".tsc-shape" not in css


def _with_total(team, total):
    t = dict(team)
    t["total_value"] = total
    return t


def test_coverage_guard_fails_closed_league_wide():
    """The 2026-12-13 production state: the player profile table was
    empty, so every rostered player was unprofiled (players=[]) while
    pick value still flowed. The old code labeled the league anyway
    (Middle Pack / pick-driven Rebuilder); the guard returns nothing."""
    teams = []
    for rid in range(1, 5):
        teams.append({
            "roster_id": rid, "name": f"T{rid}", "wins": rid, "pf": 1000.0 * rid,
            "roster_count": 20, "players": [], "total_value": 5000.0,
            "picks": [{"season": 2027, "round": 1, "original_roster_id": rid}],
        })
    out = compute_team_labels(
        teams, league_kind="dynasty",
        roster_positions=["QB", "RB", "WR", "TE", "FLEX"],
        pick_values={"2027_1_early": 800.0, "2027_1_mid": 700.0,
                     "2027_1_late": 600.0})
    assert out == {}


def test_coverage_guard_omits_only_the_thin_team():
    """League coverage healthy, one roster mostly unprofiled: that
    team alone gets no label; the rest label normally."""
    rp = ["QB", "RB", "WR", "TE", "FLEX"]
    strong = [_player(800, "Blue Chip", age=28.0),
              _player(200, "Win-Now Vet", age=30.0)]
    teams = []
    for rid in (1, 2, 3):
        teams.append({"roster_id": rid, "name": f"T{rid}", "wins": 9,
                      "pf": 2000.0, "roster_count": 2, "picks": [],
                      "players": list(strong), "total_value": 1000.0})
    teams.append({"roster_id": 4, "name": "Thin", "wins": 9, "pf": 2000.0,
                  "roster_count": 2, "picks": [],
                  "players": [_player(100, "Cornerstone", age=28.0)],
                  "total_value": 1000.0})  # coverage 0.10 < floor
    out = compute_team_labels(teams, league_kind="dynasty", roster_positions=rp)
    assert 4 not in out
    assert {1, 2, 3} <= set(out)


def test_coverage_guard_full_coverage_labels_normally():
    """total_value equal to the profiled value (the healthy state)
    changes nothing: the young/declining subject still labels."""
    rp = ["QB", "RB", "WR", "TE", "FLEX"]
    teams = [_with_total(_young_declining(1, 1000.0), 1000.0),
             _with_total(_filler("F1", 2, 2000.0), 1000.0),
             _with_total(_filler("F2", 3, 2100.0), 1000.0),
             _with_total(_filler("F3", 4, 2200.0), 1000.0)]
    out = compute_team_labels(teams, league_kind="dynasty", roster_positions=rp)
    assert out[1]["primary"] == "Rebuilder"
    assert out[1]["measures"]["coverage"] == 1.0
