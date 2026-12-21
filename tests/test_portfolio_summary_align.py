"""My Leagues summary card: shared cell template + playoff picture.

Two Dec 16 follow-ups to the split-bar record cells:
1. Only Record / Last Week carried the bar + context third row, so the
   five summary cells' values and labels sat at different heights.
   Every cell now renders the same template (value row, label row,
   fixed-height .pf-stat-zone) and the JS hydration preserves it.
2. The header line read "Still alive in 1 of 1 leagues" beside a
   Leagues cell of 11: alive_count_line was fed only the warm
   valid_leagues subset and used that subset as its own denominator,
   and nothing recomputed it as cold cards hydrated. The picture now
   counts over ALL leagues (denominator = the Leagues cell) and
   updatePlayoffPicture() recomputes it from the cards, and the card
   escalates by playoff stage (race chip, playoffs accent bar,
   championship treatment) on the same per-league fields.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("flask")

from dashboard_services.portfolio_board import (  # noqa: E402
    championship_week_reached,
    playoff_header_line,
    playoff_picture_counts,
    playoff_picture_line,
    playoff_race_reached,
    playoff_stage_for,
)

APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def _league(league_id, name, wins, losses, ties=0, **extra):
    lg = {
        "league_id": league_id,
        "name": name,
        "platform": "sleeper",
        "season": 2026,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
        "rank": 3,
        "total_teams": 10,
        "pf": 500.0,
        "total_value": 100.0,
        "all_players": {},
        "streak": [],
        "urgency": 0,
        "pos_user_vals": {},
        "pos_league_avgs": {},
        "pos_user_pctile": {},
        "pos_user_rank": {},
        "offseason": False,
        "team_name": name,
        "is_favorite": False,
    }
    lg.update(extra)
    return lg


def _render(leagues, num_leagues=None, current_week=15):
    pytest.importorskip("pandas")
    from app import app, build_portfolio_body

    tw = sum(lg["wins"] for lg in leagues)
    tl = sum(lg["losses"] for lg in leagues)
    tt = sum(lg["ties"] for lg in leagues)
    with app.test_request_context("/"):
        return build_portfolio_body(
            "kaedon", leagues, leagues, 2026,
            num_leagues=num_leagues if num_leagues is not None else len(leagues),
            total_wins=tw, total_losses=tl, total_ties=tt,
            current_week=current_week,
        )


# ── Problem 1: one shared cell template, aligned rows ──────────────────

def test_all_five_cells_render_the_third_zone():
    leagues = [_league("1", "Alpha", 3, 1), _league("2", "Beta", 2, 2)]
    html = _render(leagues)
    # Leagues, Record, Last Week, This Week (proj), Next Deadline.
    assert html.count("pf-stat-zone") >= 5
    for hook in (
        "data-portfolio-league-ctx",
        "data-portfolio-agg-split", "data-portfolio-agg-ctx",
        "data-portfolio-lw-split", "data-portfolio-lw-ctx",
        "data-portfolio-proj-split", "data-portfolio-proj-ctx",
        "data-portfolio-deadline-ctx",
    ):
        assert hook in html, hook
    # Bar-less cells keep an invisible bar slot so their context line
    # sits on the same row as the barred cells'.
    assert html.count("pf-stat-split pf-stat-split--empty") == 2


def test_cell_template_css_has_fixed_rows():
    assert ".pf-stat-val{" in APP_PY
    assert "height:29px;line-height:29px;" in APP_PY
    assert ".pf-stat-zone{height:25px;" in APP_PY
    assert "display:flex;flex-direction:column;align-items:center;}" in APP_PY
    assert ".pf-stat-split--empty{visibility:hidden;}" in APP_PY
    # The banned pill radius must not sneak back in with the new CSS.
    assert ".pf-stat-split{" in APP_PY and "border-radius:99px" in APP_PY


def test_proj_tile_hydration_fills_its_bar():
    assert "data-portfolio-proj-split" in APP_JS
    assert "'% proj win rate'" in APP_JS


# ── Problem 2: counts over ALL leagues, lively line ────────────────────

def _pic_leagues():
    # 8 in, 2 out, 1 not started (still alive / undecided).
    leagues = (
        [{"playoffs_started": True, "playoff_alive": True}] * 8
        + [{"playoffs_started": True, "playoff_alive": False}] * 2
        + [{"playoffs_started": False, "playoff_alive": None}]
    )
    return leagues


def test_picture_counts_use_total_denominator_not_warm_subset():
    counts = playoff_picture_counts(_pic_leagues(), total=11)
    assert counts == {"in": 8, "out": 2, "alive": 1, "unknown": 0,
                      "total": 11, "decided": 10}
    # The old bug: a warm subset of one known league must not read as
    # the whole portfolio; the missing ten are unknown, not absent.
    warm_only = playoff_picture_counts(
        [{"playoffs_started": True, "playoff_alive": True}], total=11)
    assert warm_only["unknown"] == 10
    assert warm_only["total"] == 11


def test_picture_line_wording():
    assert playoff_picture_line(_pic_leagues(), total=11) == (
        "In the playoffs in 8 of 11 leagues · 1 still alive · 2 eliminated"
    )
    # Unknowns present: counts phrased plainly, no false denominator.
    warm_only = playoff_picture_line(
        [{"playoffs_started": True, "playoff_alive": True}], total=11)
    assert warm_only == "In the playoffs in 1 league"
    # Nothing decided yet (regular season): no line at all.
    assert playoff_picture_line(
        [{"playoffs_started": False, "playoff_alive": None}], total=1) == ""
    assert playoff_picture_line([], total=0) == ""


def test_header_line_renders_in_summary_html():
    leagues = [
        _league("1", "Alpha", 9, 5, playoffs_started=True, playoff_alive=True),
        _league("2", "Beta", 3, 11, playoffs_started=True, playoff_alive=False),
        _league("3", "Gamma", 7, 7, playoffs_started=False, playoff_alive=None),
    ]
    html = _render(leagues, num_leagues=3)
    assert "data-portfolio-playoff-line" in html
    assert ("In the playoffs in 1 of 3 leagues · 1 still alive "
            "· 1 eliminated") in html
    # The Leagues cell context never restates the in-the-playoffs
    # count the status line already carries (Kaedon, Dec 16): the
    # element renders, empty, keeping the shared template aligned.
    assert "data-portfolio-league-ctx></div>" in html
    # Cards carry the playoff hooks the client recount reads.
    assert "data-playoff-started='true'" in html
    assert "data-playoff-alive='false'" in html


def test_js_recompute_is_wired_to_card_hydration():
    assert "function updatePlayoffPicture()" in APP_JS
    assert "card.dataset.playoffStarted" in APP_JS
    assert "card.dataset.playoffAlive" in APP_JS
    assert "updatePlayoffPicture();" in APP_JS
    # Word-for-word mirror of the Python segments.
    assert "'In the playoffs in '" in APP_JS
    assert "' still alive'" in APP_JS
    assert "' eliminated'" in APP_JS


# ── Added scope: stage escalation ───────────────────────────────────────

_FMT = {"playoff_teams": 6, "weeks_per_round": 1, "final_weeks": 1,
        "reseed": False}


def test_championship_week_derivation():
    # 6 teams -> bracket size 8 -> 3 rounds -> final starts pws + 2.
    assert championship_week_reached(_FMT, 15, 17) is True
    assert championship_week_reached(_FMT, 15, 16) is False
    assert championship_week_reached(None, 15, 17) is False
    assert championship_week_reached(_FMT, 0, 17) is False
    assert championship_week_reached(_FMT, 15, 0) is False


def test_race_gate_matches_title_gate():
    assert playoff_race_reached(_FMT, 5) is True
    assert playoff_race_reached(_FMT, 6) is False
    assert playoff_race_reached(None, 3) is False
    assert playoff_race_reached(_FMT, None) is False


def test_stage_boundaries():
    regular = playoff_stage_for(
        [{"playoffs_started": False, "playoff_alive": None}], total=1)
    assert regular["stage"] == "regular"
    race = playoff_stage_for(
        [{"playoffs_started": False, "playoff_alive": None,
          "playoff_race": True}], total=1)
    assert race["stage"] == "race"
    playoffs = playoff_stage_for(
        [{"playoffs_started": True, "playoff_alive": True}], total=1)
    assert playoffs["stage"] == "playoffs" and playoffs["title"] == 0
    champ = playoff_stage_for(
        [{"playoffs_started": True, "playoff_alive": True,
          "championship_week": True}], total=1)
    assert champ["stage"] == "championship" and champ["title"] == 1
    # Eliminated-only: furthest stage is playoffs, never championship
    # treatment, even in a championship week.
    elim_only = playoff_stage_for(
        [{"playoffs_started": True, "playoff_alive": False,
          "championship_week": True}], total=1)
    assert elim_only["stage"] == "playoffs" and elim_only["title"] == 0
    # Monotonic: race + playoffs resolves to playoffs.
    mixed = playoff_stage_for(
        [{"playoffs_started": False, "playoff_alive": None,
          "playoff_race": True},
         {"playoffs_started": True, "playoff_alive": False}], total=2)
    assert mixed["stage"] == "playoffs"


def test_championship_header_line_leads_with_title():
    leagues = [
        {"playoffs_started": True, "playoff_alive": True,
         "championship_week": True},
        {"playoffs_started": True, "playoff_alive": False},
        {"playoffs_started": False, "playoff_alive": None},
    ]
    assert playoff_header_line(leagues, total=3) == (
        "Playing for the title in 1 of 3 leagues · 1 still alive "
        "· 1 eliminated"
    )


def test_stage_treatments_render():
    race = _render([_league("1", "Alpha", 9, 5, playoffs_started=False,
                            playoff_alive=None, playoff_race=True)])
    assert "data-portfolio-stage='race'" in race
    assert "data-portfolio-stage-chip>Playoff race</span>" in race
    assert "card pf-summary-card--playoffs" not in race
    # Stage 2 carries NO status line and no counts anywhere (Kaedon,
    # Dec 16): the chip is the only change. The picture text span is
    # empty and the Leagues cell context is empty too.
    assert "<span data-portfolio-playoff-text></span>" in race
    assert "data-portfolio-league-ctx></div>" in race
    assert playoff_header_line(
        [{"playoffs_started": False, "playoff_alive": None,
          "playoff_race": True}], total=1) == ""

    playoffs = _render([_league(
        "1", "Alpha", 9, 5, playoffs_started=True, playoff_alive=True)])
    assert "data-portfolio-stage='playoffs'" in playoffs
    assert "card pf-summary-card pf-summary-card--playoffs" in playoffs
    assert "data-portfolio-stage-chip>Playoffs</span>" in playoffs
    # Stage 3 chip is navy; the race chip above stays sky.
    assert "class='pf-stage-chip pf-stage-chip--navy'" in playoffs
    assert "class='pf-stage-chip' data-portfolio-stage-chip" in race

    champ = _render([_league(
        "1", "Alpha", 9, 5, playoffs_started=True, playoff_alive=True,
        championship_week=True)])
    assert "data-portfolio-stage='championship'" in champ
    assert "card pf-summary-card pf-summary-card--championship" in champ
    assert "Championship Week" in champ
    assert "Playing for the title in 1 of 1 leagues" in champ
    # Stage 4: navy header band (white title via CSS), sky chip on it.
    assert "pf-summary-head--champ" in champ
    assert "class='pf-stage-chip pf-stage-chip--navy'" not in champ

    regular = _render([_league("1", "Alpha", 9, 5)])
    assert "data-portfolio-stage='regular'" in regular
    assert "card pf-summary-card--playoffs" not in regular
    assert "card pf-summary-card--championship" not in regular
    chip = re.search(r"data-portfolio-stage-chip[^>]*>([^<]*)</span>", regular)
    assert chip and chip.group(1) == ""


def test_chip_sits_in_title_row_not_under_signed_in():
    # Kaedon, Dec 16: the chip belongs beside the summary heading, in
    # every stage; under Signed in there is only the status line
    # (stages 3-4) or nothing (stage 2). The heading itself was renamed
    # "My Leagues" -> "Overview" on 2026-12-21 (the league cards card
    # keeps "My Leagues"; two cards shared the name).
    html = _render([_league(
        "1", "Alpha", 9, 5, playoffs_started=True, playoff_alive=True)])
    i_title = html.index("Overview</h1>")
    i_chip = html.index("data-portfolio-stage-chip")
    i_line = html.index("data-portfolio-playoff-line")
    assert i_title < i_chip < i_line
    line_div = html[i_line:html.index("</div>", i_line)]
    assert "pf-stage-chip" not in line_div


def test_stage_js_mirror_present():
    assert "'Championship Week'" in APP_JS
    assert "'Playoff race'" in APP_JS
    assert "pf-summary-card--championship" in APP_JS
    assert "'Playing for the title in '" in APP_JS
    assert "pf-stage-chip--navy" in APP_JS
    assert "pf-summary-head--champ" in APP_JS


def test_playoffs_accent_bar_is_clipped_to_card_corners():
    # Kaedon, Dec 20: the navy top bar poked square corners past the
    # card's rounded top edge. A 4px-tall ::before cannot carry the
    # card's 12px radius (radii scale down to the bar's own height),
    # so the bar must sit flush inside the card and the card must
    # clip it: overflow:hidden on .pf-summary-card, no -1px offsets,
    # no border-radius on the bar itself.
    assert ".pf-summary-card{position:relative;overflow:hidden;}" in APP_PY
    bar = re.search(
        r"\.pf-summary-card--playoffs::before(.*?)linear-gradient",
        APP_PY, re.S)
    assert bar, "playoffs accent bar rule missing"
    assert "top:0;left:0;right:0;height:4px;" in bar.group(1)
    assert "-1px" not in bar.group(1)
    assert "border-radius" not in bar.group(1)
