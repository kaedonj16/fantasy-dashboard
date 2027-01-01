"""Season in Review card (2026-12-31): LEAGUE-ONLY trim + the shared
rail header. Kaedon: the card's personal content (record, PF, best /
worst week, streak, all-play, deserved seed, personal playoff finish)
duplicated the Personal Wrapped deck the Your Recap card launches, so
the card now carries the league as a whole only -- regular-season
scoring totals, the final playoff spot race, and the bracket-confirmed
championship pairing. He also flagged the header band being slightly
off the other rail cards' colour: the head now matches the shared
rail template (#0d2137) exactly.

Pins:
- In the dashboard left rail Front Office renders first, then the
  card, then Standings (settled 2026-12-30 rail order).
- Header band: shared template values (#0d2137, 18px 22px padding,
  32px translucent icon chip, 800 title, rgba(255,255,255,0.6) sub),
  league-scoped sub (no viewer team), league meta at the right edge.
- Body: a lead line, then ONE shared .sr-row template for every stat:
  Total Points / Avg Team Score / Biggest Week (league total, not a
  single team's) / Scoring Spread, all regular-season only.
- NO personal content anywhere: no viewer record / PF / best or worst
  week / streak / all-play / deserved seed / personal finish, and the
  viewer's team name never appears as the card's subject.
- Playoffs block is FAIL-CLOSED: the championship pairing renders
  only from a positively identified winners-bracket final with both
  finalists resolved, and no champion is ever stated (decided or
  not). The final-playoff-spot row comes from the standings frame.
- CSS: no 999px radius, dark theme shadow token, mobile flow order
  (hero, Jump bar and alert banner always above Your Recap, which
  stays above Season in Review; #4082/#4093/#4094 pins).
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
    # Regular season, weeks 1-4: owner i scores 100 + 10*i + week.
    # Week totals 1460/1470/1480/1490, grand total 5900 over 40
    # team-weeks (avg 147.5); team PF totals 410 + 40*i, so the
    # scoring spread is 770 - 410 = 360.
    for wk in (1, 2, 3, 4):
        for i, owner in enumerate(owners):
            rows.append({"week": wk, "owner": owner,
                         "points": 100.0 + 10 * i + wk,
                         "points_against": 120.0, "finalized": True})
    # Playoff weeks carry absurd points and must NOT enter any total.
    for wk in (15, 16):
        for owner in owners:
            rows.append({"week": wk, "owner": owner, "points": 999.0,
                         "points_against": 1.0, "finalized": True})
    df = pd.DataFrame(rows)
    wins = {9: 4, 8: 3, 7: 3, 6: 2, 5: 2, 4: 1, 3: 1, 2: 1, 1: 0, 0: 0}
    ts = pd.DataFrame([
        {"owner": o,
         "Wins": wins[i],
         "Losses": 4 - wins[i],
         "PF": 410.0 + 40 * i,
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


# Winners bracket: the p=1 championship (round 2) pairs Team 3 (rid 3)
# with Nunky Figgas (rid 2) and is UNDECIDED -- the pairing renders,
# no champion does. A p=5 placement match shares the round, so the
# final must be picked by p, not by round alone.
WINNERS_BRACKET = [
    {"m": 1, "r": 1, "t1": 1, "t2": 5, "w": 1, "l": 5},
    {"m": 2, "r": 1, "t1": 3, "t2": 4, "w": 3, "l": 4},
    {"m": 3, "r": 2, "p": 1, "t1": 3, "t2": 2},
    {"m": 4, "r": 2, "p": 5, "t1": 1, "t2": 5, "w": 5, "l": 1},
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
    # League-scoped sub: no viewer team as the card's subject.
    assert "League-wide" in card
    assert "Weeks 1&ndash;4" in card  # week span lives on the totals row
    # League meta at the band's right edge.
    assert "cc-sr-meta" in card
    assert "blackedraw" in card and "10 teams" in card


def test_header_matches_shared_rail_template():
    head = re.search(r"(?m)^\.cc-sr-head\s*\{([^}]*)\}", CSS).group(1)
    assert "background: #0d2137" in head
    assert "padding: 18px 22px" in head
    assert "#122d4b" not in head
    icon = re.search(r"(?m)^\.cc-sr-head-icon\s*\{([^}]*)\}", CSS).group(1)
    assert "width: 32px" in icon and "height: 32px" in icon
    assert "border-radius: 8px" in icon
    assert "background: rgba(255, 255, 255, 0.12)" in icon
    title = re.search(r"(?m)^\.cc-sr-title\s*\{([^}]*)\}", CSS).group(1)
    assert "font-weight: 800" in title
    sub = re.search(r"(?m)^\.cc-sr-sub\s*\{([^}]*)\}", CSS).group(1)
    assert "color: rgba(255, 255, 255, 0.6)" in sub
    meta = re.search(r"(?m)^\.cc-sr-meta\s*\{([^}]*)\}", CSS).group(1)
    assert "color: rgba(255, 255, 255, 0.6)" in meta
    # The old off-family values are gone from the whole stylesheet.
    assert "#24466b" not in CSS
    assert "#9db4cc" not in CSS


# ── Body rows: league only ───────────────────────────────────────────

def test_body_uses_one_shared_row_template(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "sr-grid" not in card and "sr-stat" not in card
    rows = re.findall(r"<div class='sr-row'>", card)
    # Total Points, Avg Team Score, Biggest Week, Scoring Spread +
    # the playoffs block's Final Playoff Spot and Championship rows.
    assert len(rows) == 6, rows
    for label in ("Total Points", "Avg Team Score", "Biggest Week",
                  "Scoring Spread", "Final Playoff Spot", "Championship"):
        assert label in card


def test_league_totals_are_regular_season_only(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "5,900" in card          # total points, weeks 1-4 only
    assert "147.5" in card          # avg team score
    assert "1,490" in card          # biggest week (league total)
    assert "Week 4" in card
    assert "360" in card            # scoring spread 770 - 410
    assert "999" not in card        # playoff-week points never leak in


def test_no_personal_content_anywhere(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    for label in ("Record", "Points For", "Worst Week",
                  "Longest Streak", "All-Play", "Deserved Seed"):
        assert f"<div class='sr-row-label'>{label}</div>" not in card
    assert "Finished" not in card
    assert "place finish" not in card
    # The viewer's team is not the card's subject and (in this
    # fixture) appears nowhere at all.
    assert WARRIORS not in card


def test_lead_line_from_final_spot_tie(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "cc-sr-lead" in card
    # Team 5 / Team 4 / Team 3 all finished 1-3; the 6th seed went to
    # Team 5 on points for (570 vs 530 vs 490).
    assert ("Three teams tied for the last playoff spot, and points "
            "for settled it.") in card
    assert "Final Playoff Spot" in card
    assert "1-3" in card
    assert "Team 5 570" in card and "Team 4 530" in card
    assert "Team 3 490" in card
    assert "6th seed on points for" in card


def test_footer_links_are_rows(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert card.count('class="sr-link"') == 2
    assert card.count("fa-chevron-right") == 2
    assert "League History" in card and "Awards" in card


# ── Playoffs block: fail-closed ──────────────────────────────────────

def test_championship_pairing_from_undecided_final(app_env, monkeypatch):
    card = _card(app_env, monkeypatch)
    assert "sr-po" in card
    assert "Championship" in card
    assert "Team 3 vs Nunky Figgas" in card
    # Round 2 starts one week after the playoff start (15) -> Week 16.
    assert "Week 16" in card
    # No champion is stated while the final is undecided.
    assert "Champion:" not in card
    assert "won the Championship" not in card


def test_championship_pairing_still_no_champion_when_decided(
        app_env, monkeypatch):
    decided = [dict(m) for m in WINNERS_BRACKET]
    decided[2] = {"m": 3, "r": 2, "p": 1, "t1": 3, "t2": 2, "w": 3, "l": 2}
    card = _card(app_env, monkeypatch, winners=decided)
    # The pairing row is about who reached the final; this card never
    # crowns anyone (the Wrapped / History surfaces own the result).
    assert "Team 3 vs Nunky Figgas" in card
    assert "Champion:" not in card
    assert "Finished" not in card


def test_playoffs_block_without_bracket_keeps_only_final_spot(
        app_env, monkeypatch):
    card = _card(app_env, monkeypatch, winners=[])
    assert "Championship" not in card
    assert "Final Playoff Spot" in card
    assert "1-3" in card


def test_card_renders_without_a_viewer(app_env, monkeypatch):
    # League-only means no viewer is needed: the generic / offseason
    # renders get the same card.
    import dashboard_services.platform_api as papi

    monkeypatch.setattr(
        papi, "get_bracket",
        lambda platform, league_id, kind, season: [])
    ctx, df, ts = _fixtures()
    with app_env.app.test_request_context("/sleeper/2026/L/dashboard"):
        card = app_env._render_season_review_card(ctx, None, df, ts)
    assert 'id="dash-sec-season-review"' in card
    assert "5,900" in card


# ── CSS pins ─────────────────────────────────────────────────────────

def test_css_row_language():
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
    # Review moves near the top of the flattened stack, directly
    # under Your Recap. But the Jump to bar (order 2) and the
    # ScoreZone alert banner (order 3) sit above BOTH recap cards
    # always (Kaedon: "the jump to and alert banner should be above
    # that always"), under the hero (order 1). Your Recap (the
    # matchup card in its recap state) is order 4: the launcher card
    # comes before the review it points at (order 5). No ties in
    # this run. Front Office and Standings keep their normal mobile
    # stack slots; the whole rail does NOT move up.
    assert ".os-layout .cc-sr-card { order: 5; }" in CSS
    assert ".os-layout #dash-sec-season-review { order: 5; }" in CSS
    assert ".os-layout .os-hero-strip { order: 1; }" in CSS
    assert ".os-layout .dash-jump-nav { order: 2; }" in CSS
    assert ".os-layout .weekly-rz-cta { order: 3; }" in CSS
    assert ".os-layout .os-matchup-preview { order: 4; }" in CSS
    assert ".os-layout .cc-fo-card { order: 9; }" in CSS
    assert ".os-layout .cc-st-card { order: 10; }" in CSS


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
