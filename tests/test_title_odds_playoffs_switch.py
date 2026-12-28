"""Playoffs-phase headline odds: Playoff Odds switch to Title Odds.

Once a league's playoffs have started, surfaces that foreground Playoff
Odds as the headline stat (league home hero, team modal, Teams drawer,
Front Office headline) switch to Title Odds from the separate
championship sim. These tests exec the REAL shared helpers out of
app.py (the same slice pattern as test_hub_playoff_odds_display) and
pin the source contracts for the client-side mirrors.
"""

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
DASH_PY = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
    encoding="utf-8"
)
TEAMS_JS = (ROOT / "static" / "teams.js").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
FO_PY = (ROOT / "dashboard_services" / "ai" / "front_office_report.py").read_text(
    encoding="utf-8"
)
TEAMS_PY = (ROOT / "dashboard_services" / "pages" / "teams_page.py").read_text(
    encoding="utf-8"
)


def _load_helpers():
    start = APP_PY.index("def _fmt_playoff_pct_display")
    end = APP_PY.index("# Cache for share card HTML", start)
    ns = {"math": math}
    exec(APP_PY[start:end], ns)
    return ns["_playoffs_started"], ns["_title_tile_from_cache"], ns[
        "_playoff_tile_from_cache"
    ]


STARTED, TITLE_TILE, TILE = _load_helpers()

COMPLETE = [{"roster_id": 1, "playoff_pct": 100.0, "bye_pct": 0.0,
             "first_seed_pct": 100.0, "is_complete": True}]
CHAMP = [{"roster_id": 1, "title_pct": 25.94, "semis_pct": 62.0,
          "final_pct": 41.0}]


# ---------------------------------------------------------------------------
# _playoffs_started: the trigger is the league's own playoff start
# ---------------------------------------------------------------------------

def test_started_when_regular_season_complete():
    assert STARTED(COMPLETE) is True


def test_started_by_week_against_league_playoff_start():
    rows = [{"roster_id": 1, "playoff_pct": 88.0}]
    assert STARTED(rows, current_week=15, playoff_week_start=15) is True
    assert STARTED(rows, current_week=16, playoff_week_start=15) is True


def test_not_started_before_playoffs():
    rows = [{"roster_id": 1, "playoff_pct": 88.0}]
    assert STARTED(rows, current_week=14, playoff_week_start=15) is False
    assert STARTED([], current_week=3, playoff_week_start=15) is False


def test_unknown_playoff_start_never_fires_on_week_alone():
    rows = [{"roster_id": 1, "playoff_pct": 88.0}]
    assert STARTED(rows, current_week=17, playoff_week_start=None) is False
    assert STARTED(rows, current_week=17, playoff_week_start=0) is False


# ---------------------------------------------------------------------------
# _title_tile_from_cache: the switch itself
# ---------------------------------------------------------------------------

def test_pre_playoffs_no_switch_even_with_title_rows():
    rows = [{"roster_id": 1, "playoff_pct": 88.0, "bye_pct": 12.0}]
    assert TITLE_TILE(rows, 1, CHAMP, current_week=14,
                      playoff_week_start=15) is None
    # And the regular tile is untouched pre-playoffs.
    assert TILE(rows, 1, title_pct=25.94) == (
        "88.0", "Title: 25.9% · Bye: 12.0%")


def test_playoffs_started_shows_title_odds():
    assert TITLE_TILE(COMPLETE, 1, CHAMP) == (
        "Title odds", "25.9", "Alive in the playoffs")


def test_playoffs_started_by_week_shows_title_odds():
    rows = [{"roster_id": 1, "playoff_pct": 100.0, "bye_pct": 0.0}]
    assert TITLE_TILE(rows, 1, CHAMP, current_week=15,
                      playoff_week_start=15) == (
        "Title odds", "25.9", "Alive in the playoffs")


def test_bye_team_subtitle_names_the_bye():
    rows = [{"roster_id": 1, "playoff_pct": 100.0, "bye_pct": 100.0,
             "is_complete": True}]
    assert TITLE_TILE(rows, 1, CHAMP) == (
        "Title odds", "25.9", "Alive · First-round bye")


def test_eliminated_team_reads_zero_and_eliminated():
    rows = [{"roster_id": 2, "playoff_pct": 0.0, "bye_pct": 0.0,
             "is_complete": True}]
    champ = [{"roster_id": 2, "title_pct": 0.0}]
    assert TITLE_TILE(rows, 2, champ) == ("Title odds", "0", "Eliminated")


def test_title_value_never_reads_100():
    champ = [{"roster_id": 1, "title_pct": 99.99}]
    label, pct, _sub = TITLE_TILE(COMPLETE, 1, champ)
    assert (label, pct) == ("Title odds", "99.9")


def test_fallback_when_title_unavailable():
    # No championship rows at all (cold cache / unverified format).
    assert TITLE_TILE(COMPLETE, 1, []) is None
    assert TITLE_TILE(COMPLETE, 1, None) is None
    # Championship rows exist but not for this roster.
    assert TITLE_TILE(COMPLETE, 9, CHAMP) is None
    # Title value missing / unparseable.
    assert TITLE_TILE(COMPLETE, 1, [{"roster_id": 1}]) is None
    assert TITLE_TILE(COMPLETE, 1, [{"roster_id": 1, "title_pct": "n/a"}]) is None
    # The caller then falls back to the regular tile, unchanged.
    assert TILE(COMPLETE, 1) == ("100", "Clinched")


# ---------------------------------------------------------------------------
# Source contracts: every swept surface uses the same switch
# ---------------------------------------------------------------------------

def test_dashboard_hero_uses_shared_helper_server_and_client():
    assert "_title_tile_from_cache(" in DASH_PY
    assert "var titleMode = playoffsStarted" in DASH_PY
    assert "labelEl.textContent = titleMode ? 'Title odds' : 'Playoff odds'" in DASH_PY
    assert 'id="dash-playoff-label"' in DASH_PY


def test_team_modal_hides_playoff_tile_once_playoffs_start_with_title():
    assert "!(data.playoffs_started && data.title_odds != null)" in APP_JS
    assert '"playoffs_started": bool(playoffs_started)' in APP_PY


def test_teams_drawer_switches_its_pill():
    assert '"playoffs_started": _playoffs_started_tp' in TEAMS_PY
    assert "var titleMode = !!(t.playoffs_started && titleTxt);" in TEAMS_JS
    assert "Title odds <b>" in TEAMS_JS


def test_front_office_headline_switches():
    # v10 layout: the card meta line and the modal hero each carry the
    # switched odds pair (same playoffs-started + title_pct gate).
    assert 'pct, pct_label = data.get("title_pct"), "title odds"' in FO_PY
    assert '_hpct, _hlabel = data.get("title_pct"), "title odds"' in FO_PY
    assert '"title_pct": _title_pct' in FO_PY
