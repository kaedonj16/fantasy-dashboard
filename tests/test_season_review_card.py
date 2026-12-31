"""Season in Review card (2026-12-30): rail placement + the approved
body redesign. Kaedon: the card "looks bad and is hidden below the
standings, make it look better and put it above standings", then
approved the body mock ("good"): the rail cards' navy band header,
League Awards row language instead of tiles, and a Playoffs block.

Pins:
- In the dashboard left rail Front Office renders first, then the
  card, then Standings (Front Office / Season in Review / Standings;
  Kaedon, 2026-12-30: "FO report should still be at the top").
- Header band: trophy chip, title + team sub inside the band, league
  meta at the right edge.
- Body: a lead line, then ONE shared .sr-row template for every stat
  (rank sub-lines carry the .rank sky treatment).
- Playoffs block is FAIL-CLOSED: the finish line and the deciding
  game row render only from decided bracket matches (the same
  discipline as confirmed_placement_finish); with no bracket the
  block keeps only the Deserved Seed row.
- CSS: navy band #122d4b, no 999px radius, dark theme shadow token,
  mobile flow order.
"""
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text()
DASH_PY = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text()
CSS = (ROOT / "static" / "dashboard.css").read_text()

WARRIORS = "reg season warriors"
NUNKY = "Nunky Figgas"


@pytest.fixture()
def app_env(monkeypatch):
    import app

    monkeypatch.setattr(
        app, "get_nfl_state",
        lambda: {"season": "2026", "season_type": "reg", "week": 4},
    )
    monkeypatch.setattr(app, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: True)
    monkeypatch.setattr(app, "_games_live_or_imminent", lambda *a, **k: False)
    monkeypatch.setattr(app, "_breakouts_are_new", lambda: False)
    monkeypatch.setattr(app, "_nav_show_keeper", lambda *a, **k: True)
    monkeypatch.setattr(app, "_nav_is_best_ball", lambda *a, **k: False)
    return app


def _fixtures():
    import pandas as pd

    owners = [WARRIORS, NUNKY] + [f"Team {i}" for i in range(3, 11)]
    rows = []
    war_points = {1: 199.0, 2: 150.0, 3: 160.0, 4: 99.0,
                  15: 130.0, 16: 102.34}
    for wk in (1, 2, 3, 4, 15, 16):
        for i, owner in enumerate(owners):
            if owner == WARRIORS:
                pts = war_points[wk]
                opp = 90.0 if wk not in (4, 16) else (
                    140.0 if wk == 4 else 123.90)
            elif owner == NUNKY and wk == 16:
                pts, opp = 123.90, 102.34
            else:
                pts = 100.0 + i
                opp = 100.0 + ((i + 3) % 10)
            rows.append({"week": wk, "owner": owner, "points": pts,
                         "points_against": opp, "finalized": True})
    df = pd.DataFrame(rows)
    wins = {WARRIORS: 3, NUNKY: 5, "Team 3": 4}
    ts = pd.DataFrame([
        {"owner": o,
         "Wins": wins.get(o, 1),
         "PF": 2354.0 if o == WARRIORS else (
             2400.0 if o == NUNKY else 400.0 + i),
         "PA": 500.0 + i}
        for i, o in enumerate(owners)
    ])
    ctx = {"platform": "sleeper", "season": 2026, "current_season": 2026,
           "league_id": "L",
           "league": {"name": "blackedraw"},
           "league_settings": {"playoff_week_start": 15,
                               "playoff_round_type": 0},
           "roster_map": {str(i + 1): o for i, o in enumerate(owners)},
           "viewer": {"viewer_roster_id": "1",
                      "viewer_team_name": WARRIORS}}
    return ctx, df, ts


# Winners bracket: warriors (rid 1) lose the decided p=5 placement
# game in round 2 to Nunky Figgas (rid 2) -> confirmed finish 6th,
# game week = playoff start 15 + round 2 - 1 = week 16.
WINNERS_BRACKET = [
    {"m": 1, "r": 1, "t1": 1, "t2": 5, "w": 1, "l": 5},
    {"m": 2, "r": 1, "t1": 3, "t2": 4, "w": 3, "l": 4},
    {"m": 3, "r": 2, "p": 1, "t1": 3, "t2": 2, "w": 3, "l": 2},
    {"m": 4, "r": 2, "p": 5, "t1": 1, "t2": 2, "w": 2, "l": 1},
]


def _card(app, monkeypatch, winners="default"):
    import dashboard_services.platform_api as papi

    if winners == "default":
        winners = WINNERS_BRACKET
    monkeypatch.setattr(
        papi, "get_bracket",
        lambda platform, league_id, kind, season: (
            winners if kind == "winners" else []))
    ctx, df, ts = _fixtures()
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        return app._render_season_review_card(ctx, "1", df, ts)


# ── Rail order ───────────────────────────────────────────────────────

def test_rail_order_front_office_then_review_then_standings():
    rail = DASH_PY[DASH_PY.index('<aside class="os-left-col os-side-rail">'):]
    rail = rail[:rail.index("</aside>")]
    i_front_office = rail.index("{gm_card_html}")
    i_review = rail.index("{season_review_html}")
    i_standings = rail.index('id="dash-sec-standings"')
    assert i_front_office < i_review < i_standings


# ── Header band ──────────────────────────────────────────────────────

def test_card_shell_and_band_head(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert 'class="os-side-plain cc-sr-card sr-card"' in card
    assert 'id="dash-sec-season-review"' in card
    assert "cc-sr-head" in card
    assert "fa-trophy" in card
    assert "Season in Review" in card
    assert "reg season warriors" in card
    assert "through 6 weeks" in card
    # League meta at the band's right edge.
    assert "cc-sr-meta" in card
    assert "blackedraw" in card and "10 teams" in card


# ── Body rows ────────────────────────────────────────────────────────

def test_body_uses_one_shared_row_template(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "sr-grid" not in card and "sr-stat" not in card
    rows = re.findall(r"<div class='sr-row'>", card)
    # Record, Points For, Best Week, Worst Week, Longest Streak,
    # All-Play + the playoffs block's game row and Deserved Seed row.
    assert len(rows) == 8, rows
    for label in ("Record", "Points For", "Best Week", "Worst Week",
                  "Longest Streak", "All-Play", "Deserved Seed"):
        assert label in card


def test_rank_subs_use_sky_rank_class(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert card.count("sr-row-sub sky") == 2
    assert "3rd of 10" in card
    assert "2nd in scoring" in card


def test_lead_line_summarises_the_season(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "cc-sr-lead" in card
    assert "2nd in scoring" in card and "3 seed" in card
    # The confirmed finish rides the lead's plain half.
    assert "5th-place game" in card and "6th place finish" in card


def test_footer_links_are_rows(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert card.count('class="sr-link"') == 2
    assert card.count("fa-chevron-right") == 2
    assert "League History" in card and "Awards" in card


# ── Playoffs block: fail-closed ──────────────────────────────────────

def test_playoffs_block_with_confirmed_bracket(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "sr-po" in card
    assert "Finished 6th" in card
    assert "5th Place Game" in card
    assert "Lost to Nunky Figgas" in card
    assert "102.34 &ndash; 123.90" in card
    assert "matched your seed" in card or "all-play said" in card


def test_playoffs_block_without_bracket_keeps_only_deserved_seed(
        app_env, monkeypatch):
    card = _card(app_env, monkeypatch, winners=[])
    assert "Finished 6th" not in card
    assert "place finish" not in card
    assert "5th Place Game" not in card
    assert "123.90" not in card
    # Deserved Seed is computed from the card's own data and stays.
    assert "Deserved Seed" in card


def test_confirmed_placement_game_helper():
    from utils.standings import confirmed_placement_game

    game = confirmed_placement_game(WINNERS_BRACKET, [], 1, 10)
    assert game == {"finish": 6, "label": "5th Place Game",
                    "won": False, "opponent_rid": "2", "round": 2}
    # Undecided placement game -> no game, no finish.
    undecided = [dict(m) for m in WINNERS_BRACKET]
    undecided[3] = {"m": 4, "r": 2, "p": 5, "t1": 1, "t2": 2}
    assert confirmed_placement_game(undecided, [], 1, 10) is None
    # Team absent from the bracket -> None.
    assert confirmed_placement_game(WINNERS_BRACKET, [], 9, 10) is None
    # Championship win.
    champ = [{"m": 1, "r": 2, "p": 1, "t1": 1, "t2": 2, "w": 1, "l": 2}]
    game = confirmed_placement_game(champ, [], 1, 10)
    assert game["finish"] == 1 and game["won"] is True
    assert game["label"] == "Championship"


# ── CSS pins ─────────────────────────────────────────────────────────

def test_css_band_and_row_language():
    head = re.search(r"(?m)^\.cc-sr-head\s*\{([^}]*)\}", CSS).group(1)
    assert "background: #122d4b" in head
    row = re.search(r"(?m)^\.sr-row\s*\{([^}]*)\}", CSS).group(1)
    assert "display: flex" in row
    val = re.search(r"(?m)^\.sr-row-value\s*\{([^}]*)\}", CSS).group(1)
    assert "margin-left: auto" in val and "font-size: 24px" in val
    assert ".sr-po" in CSS and ".sr-po-finish" in CSS


def test_css_card_matches_sibling_shell():
    shell = re.search(r"(?m)^\.cc-sr-card\s*\{([^}]*)\}", CSS).group(1)
    assert "border-radius: 16px" in shell
    assert "var(--card" in shell


def test_css_dark_theme_shadow_token():
    assert ":root[data-theme=\"dark\"] .cc-sr-card" in CSS
    assert ":root[data-theme=\"dark\"] .sr-row-sub.sky" in CSS


def test_no_banned_pill_radius():
    assert "border-radius: 999px" not in CSS
    assert "border-radius:999px" not in CSS


def test_mobile_flow_puts_season_review_at_top():
    # Phones only (<=768px reorg block, Kaedon 2026-12-31): Season in
    # Review moves near the top of the flattened stack -- order 3,
    # tying the ScoreZone banner / Jump bar and preceding them in the
    # DOM (left rail renders first), so it lands directly under Your
    # Recap. Your Recap (the matchup card in its recap state) stays
    # above it at order 2, directly under the hero (order 1): the
    # launcher card comes before the review it points at. Front
    # Office and Standings keep their normal mobile stack slots; the
    # whole rail does NOT move up.
    assert ".os-layout .cc-sr-card { order: 3; }" in CSS
    assert ".os-layout #dash-sec-season-review { order: 3; }" in CSS
    assert ".os-layout .os-hero-strip { order: 1; }" in CSS
    assert ".os-layout .os-matchup-preview { order: 2; }" in CSS
    assert ".os-layout .weekly-rz-cta { order: 3; }" in CSS
    assert ".os-layout .dash-jump-nav { order: 3; }" in CSS
    assert ".os-layout .cc-fo-card { order: 8; }" in CSS
    assert ".os-layout .cc-st-card { order: 9; }" in CSS


def test_desktop_left_rail_order_unchanged():
    # Desktop keeps the settled rail order in the template DOM:
    # Front Office Report, then Season in Review, then Standings.
    page = (
        Path(__file__).resolve().parents[1]
        / "dashboard_services" / "pages" / "dashboard_page.py"
    ).read_text(encoding="utf-8")
    rail = page[page.index('class="os-left-col'):page.index('class="os-main-col"')]
    assert rail.index("{gm_card_html}") < rail.index("{season_review_html}")
    assert rail.index("{season_review_html}") < rail.index('id="dash-sec-standings"')
