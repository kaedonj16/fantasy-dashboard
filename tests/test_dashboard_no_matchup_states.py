"""Dashboard no-matchup states (Kaedon, 2026-12-22).

When the viewer has no matchup for the resolved week, the league
dashboard's matchup slot must not present another team's game as
"This Week's Matchup". It renders a state card in the same
os-card/os-matchup-preview shell, derived fail-closed from the
brackets via postseason_card_info: playoff bye (feeding game only
when bracket-confirmed), toilet bowl bye (loser advances), regular
season bye, eliminated (personal recap now, league recap locked),
and season over (placement + unlocked recap). The Offseason Impact
Tracker is a link only when NFL offseason mode is actually on.
"""
import pytest

pytest.importorskip("flask")

from pathlib import Path

from dashboard_services.pages.dashboard_page import (
    no_matchup_postseason_plan,
    render_no_matchup_card,
)
from utils.standings import postseason_card_info

ROOT = Path(__file__).parents[1]
DASH_PY = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
    encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
DASH_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


# Winners bracket, 6 teams: 3/6 and 4/5 play round 1, seeds 1 and 2
# enter in round 2 (byes), round 3 is the final (p == 1).
WINNERS = [
    {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": 3, "l": 6},
    {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": 5, "l": 4},
    {"r": 2, "m": 3, "t1": 1, "t2": None, "t2_from": {"w": 1}},
    {"r": 2, "m": 4, "t1": 2, "t2": None, "t2_from": {"w": 2}},
    {"r": 3, "m": 5, "t1": None, "t2": None,
     "t1_from": {"w": 3}, "t2_from": {"w": 4}, "p": 1},
]

# Losers bracket: the LOSER of each game advances.
LOSERS = [
    {"r": 1, "m": 1, "t1": 9, "t2": 12, "w": 9, "l": 12},
    {"r": 1, "m": 2, "t1": 10, "t2": 11, "w": 10, "l": 11},
    {"r": 2, "m": 3, "t1": 7, "t2": None, "t2_from": {"l": 1}},
    {"r": 2, "m": 4, "t1": 8, "t2": None, "t2_from": {"l": 2}},
    {"r": 3, "m": 5, "t1": None, "t2": None,
     "t1_from": {"l": 3}, "t2_from": {"l": 4}},
]


def _plan(winners, losers, rid, cur=1, **kw):
    info = postseason_card_info(winners, losers, rid, cur)
    return no_matchup_postseason_plan(info, **kw)


def test_playoff_bye_plan_from_bracket():
    plan = _plan(WINNERS, [], 1)
    assert plan is not None
    assert plan["state"] == "playoff_bye"
    assert plan["feeding_match"]["m"] == 1
    assert plan["feeding_advances"] == "winner"
    assert plan["enter_round"] == 2


def test_toilet_bye_plan_loser_advances():
    plan = _plan([], LOSERS, 7)
    assert plan is not None
    assert plan["state"] == "toilet_bye"
    assert plan["feeding_match"]["m"] == 1
    assert plan["feeding_advances"] == "loser"


def test_eliminated_until_final_decided_then_season_over():
    # Roster 6 lost its round-1 game; round 2 is now being played
    # and the final is undecided.
    plan = _plan(WINNERS, [], 6, cur=2)
    assert plan is not None and plan["state"] == "eliminated"
    # Same loss, but the bracket final is now decided: season over.
    decided = [dict(b) for b in WINNERS]
    decided[2] = {"r": 2, "m": 3, "t1": 1, "t2": 3, "w": 1, "l": 3}
    decided[3] = {"r": 2, "m": 4, "t1": 2, "t2": 5, "w": 5, "l": 2}
    decided[4] = {"r": 3, "m": 5, "t1": 1, "t2": 5, "w": 1, "l": 5, "p": 1}
    info = postseason_card_info(decided, [], 6, 3)
    plan = no_matchup_postseason_plan(info, winners_complete=True)
    assert plan is not None and plan["state"] == "season_over"
    assert plan["placement"] is None


def test_champion_placement_is_season_over():
    decided = [dict(b) for b in WINNERS]
    decided[2] = {"r": 2, "m": 3, "t1": 1, "t2": 3, "w": 1, "l": 3}
    decided[3] = {"r": 2, "m": 4, "t1": 2, "t2": 5, "w": 5, "l": 2}
    decided[4] = {"r": 3, "m": 5, "t1": 1, "t2": 5, "w": 1, "l": 5, "p": 1}
    info = postseason_card_info(decided, [], 1, 3)
    plan = no_matchup_postseason_plan(info, winners_complete=True)
    assert plan is not None and plan["state"] == "season_over"
    assert plan["placement"] == "champion"


def test_unconfirmed_states_render_no_plan():
    # Team not in either bracket at all.
    assert _plan(WINNERS, LOSERS, 99) is None
    # Team with a current-round match (not a no-matchup state).
    assert _plan(WINNERS, [], 3) is None
    # No bracket info at all.
    assert no_matchup_postseason_plan(None) is None


def test_card_shell_is_the_real_matchup_card_shell():
    out = render_no_matchup_card(
        title="On Bye", subtitle="Week 15 · Playoffs",
        body_html="<div class='m-head'>slide</div>",
        href="/weekly", link_text="View bracket",
    )
    assert 'class="os-card os-matchup-preview"' in out
    assert 'id="dash-sec-matchup"' in out
    assert "os-section-title" in out and "On Bye" in out
    assert "Week 15 · Playoffs" in out
    assert "This Week's Matchup" not in out
    # The bye is stated exactly once (the title), never restated.
    assert out.count("On Bye") == 1
    assert "no game" not in out.lower()


def test_card_without_href_has_no_dead_link():
    out = render_no_matchup_card(title="Season Recap",
                                 subtitle="Week 17 · Final")
    assert "<a " not in out


def test_card_head_link_carries_attrs_when_given():
    out = render_no_matchup_card(
        title="Your Recap", subtitle="Week 17",
        href="#dash-sec-season-review", link_text="View recap",
        link_attrs='data-recap-toggle="1" aria-expanded="false"')
    assert 'data-recap-toggle="1"' in out
    assert 'href="#dash-sec-season-review"' in out


def test_dashboard_wiring_fail_closed_and_tracker_gated():
    # State derivation reuses the fail-closed bracket read and the
    # plan helper, and hides the matchup card when nothing confirms.
    assert "postseason_card_info as _pci_nm" in DASH_PY
    assert "no_matchup_postseason_plan(" in DASH_PY
    assert "_dash_hide_matchup_card" in DASH_PY
    assert "render_no_matchup_card(" in DASH_PY
    # Personal recap anchor target exists on the Season in Review card.
    assert 'id="dash-sec-season-review"' in APP_PY
    assert '"#dash-sec-season-review"' in DASH_PY
    # The generic body's review mount carries the same anchor id, so
    # the "View Your Recap" link has a target from first paint, before
    # the review fill lands (the risers mount rule).
    assert 'data-dash-section="review" id="dash-sec-season-review"' in DASH_PY
    # Eliminated card stays compact: the ready line shares its row
    # with the link, and the league-recap + tracker locked lines are
    # merged into one row (no separate tracker line in the extra).
    assert "Your Recap is ready. " in DASH_PY
    assert "It only covers your team" not in DASH_PY
    assert "League Season Recap unlocks after the " in DASH_PY
    assert "Championship. Offseason Tracker opens " in DASH_PY
    # The recap opens IN PLACE: the eliminated card embeds the Season
    # in Review card in a hidden panel and both recap links toggle
    # it, because the rail section is the last block of the left
    # column and the anchor jump clamps at the page bottom.
    assert "dashboard_season_review_html(ctx)" in DASH_PY
    assert 'id="dash-recap-panel" hidden' in DASH_PY
    assert 'data-recap-toggle="1"' in DASH_PY
    assert "__brRecapToggle" in DASH_PY
    assert ".os-recap-panel" in DASH_CSS
    # League recap link target is the real History surface.
    assert '"league_pages.page_history"' in DASH_PY
    # Tracker: linked only under the offseason-mode signal, with the
    # locked line as the default.
    assert "_nfl_offseason_mode" in DASH_PY
    assert '"page_impact_tracker"' in DASH_PY
    assert "Offseason Tracker is not available yet" in DASH_PY
    # Locked lines share the one state-line class, muted variant.
    assert ".os-matchup-next-locked" in DASH_CSS
    assert "border-radius: 999px" not in DASH_CSS
