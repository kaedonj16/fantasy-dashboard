"""Staged playoff-odds progression for the dashboard hero tile.

Kaedon (2026-12-31): the hero tile's odds follow the bracket --
Playoff Odds in the regular season, Semifinal Odds big with Title
Odds underneath in the first playoff round, Title Odds only from
the semifinals on (bye teams skip straight to Title), the tile
hidden when the team missed the playoffs, and Title Odds 0% when a
playoff team is eliminated. Every stage is fail-closed on
bracket-confirmed state (utils.standings.hero_odds_stage); the
tile values come from the championship sim's own semis/title
outputs (app._hero_staged_tile_from_cache).
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.standings import hero_odds_stage  # noqa: E402

APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
DASH_PY = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
    encoding="utf-8"
)


def _load_staged():
    start = APP_PY.index("def _fmt_playoff_pct_display")
    end = APP_PY.index("# Cache for share card HTML", start)
    ns = {"math": math}
    exec(APP_PY[start:end], ns)
    return ns["_hero_staged_tile_from_cache"]


STAGED = _load_staged()

COMPLETE = [{"roster_id": 1, "playoff_pct": 100.0, "bye_pct": 0.0,
             "first_seed_pct": 100.0, "is_complete": True}]
CHAMP = [{"roster_id": 1, "title_pct": 25.94, "semis_pct": 62.0,
          "final_pct": 41.0}]


def _bracket():
    """6-team bracket: R1 (3v6, 4v5), semis (1, 2 enter on byes), final."""
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 1, "t2": None,
         "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None,
         "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None,
         "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
    ]


# ---------------------------------------------------------------------------
# hero_odds_stage: bracket-confirmed staging
# ---------------------------------------------------------------------------

def test_first_round_team_is_chasing_semis():
    st = hero_odds_stage(_bracket(), [], 3, 1, field_size=6)
    assert st["stage"] == "semifinal_chase"


def test_bye_team_skips_straight_to_title():
    st = hero_odds_stage(_bracket(), [], 1, 1, field_size=6)
    assert st["stage"] == "title"


def test_semifinalist_is_title_stage():
    b = _bracket()
    b[0]["w"], b[0]["l"] = 3, 6
    st = hero_odds_stage(b, [], 3, 2, field_size=6)
    assert st["stage"] == "title"


def test_finalist_is_title_stage():
    b = _bracket()
    b[0]["w"], b[0]["l"] = 3, 6
    b[2]["w"], b[2]["l"] = 1, 3
    st = hero_odds_stage(b, [], 1, 3, field_size=6)
    assert st["stage"] == "title"


def test_eliminated_after_round_advances():
    b = _bracket()
    b[0]["w"], b[0]["l"] = 3, 6
    st = hero_odds_stage(b, [], 6, 2, field_size=6)
    assert st["stage"] == "eliminated"


def test_runner_up_is_eliminated():
    b = _bracket()
    b[0]["w"], b[0]["l"] = 3, 6
    b[1]["w"], b[1]["l"] = 4, 5
    b[2]["w"], b[2]["l"] = 1, 3
    b[3]["w"], b[3]["l"] = 2, 4
    b[4]["w"], b[4]["l"] = 2, 1
    st = hero_odds_stage(b, [], 1, 3, field_size=6)
    assert st["stage"] == "eliminated"


def test_champion_is_not_staged():
    b = _bracket()
    b[0]["w"], b[0]["l"] = 3, 6
    b[1]["w"], b[1]["l"] = 4, 5
    b[2]["w"], b[2]["l"] = 1, 3
    b[3]["w"], b[3]["l"] = 2, 4
    b[4]["w"], b[4]["l"] = 1, 2
    assert hero_odds_stage(b, [], 1, 3, field_size=6) is None


def test_missed_playoffs_on_complete_field():
    st = hero_odds_stage(_bracket(), [], 7, 1, field_size=6)
    assert st["stage"] == "missed"


def test_miss_needs_a_known_complete_field():
    # Unknown field size: absence proves nothing.
    assert hero_odds_stage(_bracket(), [], 7, 1) is None
    # Field not yet full in the bracket data.
    b = _bracket()
    del b[1]
    assert hero_odds_stage(b, [], 7, 1, field_size=6) is None


def test_partial_bracket_stages_nothing():
    b = _bracket()
    del b[4]  # no identifiable final
    assert hero_odds_stage(b, [], 3, 1, field_size=6) is None
    assert hero_odds_stage(b, [], 7, 1, field_size=6) is None
    assert hero_odds_stage([], [], 3, 1, field_size=6) is None


def test_two_week_round_loser_is_not_out_mid_round():
    b = _bracket()
    b[0]["w"], b[0]["l"] = 3, 6
    spans = {1: (15, 16), 2: (17, 18), 3: (19, 19)}
    # The recorded leg-1 loss does not eliminate while round 1's span
    # is still open (the aggregate can still flip in leg 2).
    st = hero_odds_stage(b, [], 6, 2, field_size=6,
                         round_weeks=spans, as_of_week=15)
    assert st is not None and st["stage"] != "eliminated"
    # Once the span has ended, the same record eliminates.
    st = hero_odds_stage(b, [], 6, 2, field_size=6,
                         round_weeks=spans, as_of_week=16)
    assert st["stage"] == "eliminated"


# ---------------------------------------------------------------------------
# _hero_staged_tile_from_cache: values from the championship sim
# ---------------------------------------------------------------------------

def test_semifinal_stage_big_semi_title_underneath():
    out = STAGED(COMPLETE, 1, CHAMP, {"stage": "semifinal_chase"})
    assert out == {"label": "Semifinal odds", "pct": "62.0",
                   "sub": "Title odds 25.9%"}


def test_title_stage_is_title_odds():
    out = STAGED(COMPLETE, 1, CHAMP, {"stage": "title"})
    assert out == {"label": "Title odds", "pct": "25.9",
                   "sub": "Alive in the playoffs"}


def test_missed_stage_hides():
    assert STAGED(COMPLETE, 1, CHAMP, {"stage": "missed"}) == {"hide": True}


def test_eliminated_stage_is_zero_without_a_sim():
    out = STAGED(COMPLETE, 1, [], {"stage": "eliminated"})
    assert out == {"label": "Title odds", "pct": "0", "sub": "Eliminated"}


def test_no_stage_or_pre_playoffs_falls_back():
    assert STAGED(COMPLETE, 1, CHAMP, None) is None
    assert STAGED(COMPLETE, 1, CHAMP, {"stage": "bogus"}) is None
    rows = [{"roster_id": 1, "playoff_pct": 88.0, "bye_pct": 12.0}]
    assert STAGED(rows, 1, CHAMP, {"stage": "semifinal_chase"},
                  current_week=14, playoff_week_start=15) is None


def test_semifinal_stage_needs_the_sim_row():
    # No champ row / no semis value: fall back, never invent a number.
    assert STAGED(COMPLETE, 1, [], {"stage": "semifinal_chase"}) is None
    assert STAGED(COMPLETE, 1, [{"roster_id": 1, "title_pct": 25.94}],
                  {"stage": "semifinal_chase"}) is None
    assert STAGED(COMPLETE, 9, CHAMP, {"stage": "semifinal_chase"}) is None


# ---------------------------------------------------------------------------
# Source contracts: hero server + client + API all stage the same way
# ---------------------------------------------------------------------------

def test_hero_server_and_client_use_the_stage():
    assert "_hero_staged_tile_from_cache(" in DASH_PY
    assert "hero_odds_stage as _hos_stage" in DASH_PY
    assert "_po_hide" in DASH_PY
    assert "var heroStage = (d.hero_stage || {{}})[String(rid)] || null;" in DASH_PY
    assert "heroStage === 'missed'" in DASH_PY
    assert "label: 'Semifinal odds'" in DASH_PY


def test_api_serves_hero_stage():
    assert '"hero_stage": hero_stage' in APP_PY
    assert "hero_odds_stage as _hos_hs" in APP_PY
