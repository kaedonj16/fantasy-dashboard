"""My Leagues kebab + corner folds (Kaedon, 2026-12-31).

The card header carries the kebab ONLY: the favorite star button and
the default checkbox are gone. Favorite / default / remove are
plain-text items in the kebab menu. A favorite league is denoted by a
gold corner fold (white star) in the card's top-left corner and the
default league by a navy corner fold (white check) in the top-right
corner; both folds are absolute overlays that also render over the
postseason banner strip and never shift the team name.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("flask")
pytest.importorskip("pandas")

APP_PY = (ROOT / "app.py").read_text()


def _league(**kw):
    lg = {
        "league_id": "1", "name": "Alpha League", "platform": "sleeper",
        "season": 2026, "wins": 6, "losses": 1, "ties": 0,
        "record": "6-1", "rank": 1, "total_teams": 10, "pf": 900.0,
        "total_value": 4200.0, "all_players": {}, "streak": ["L", "W", "W"],
        "urgency": 3, "pos_user_vals": {}, "pos_league_avgs": {},
        "pos_user_pctile": {},
        "pos_user_rank": {"QB": 5, "RB": 3, "WR": 1, "TE": 8},
        "offseason": False, "team_name": "Caleb's Casting Couch",
        "is_favorite": False, "is_default": False,
        "posture": "Contender", "posture_cls": "win",
        "posture_color": "#22c55e", "posture_shape": "TOP-HEAVY",
    }
    lg.update(kw)
    return lg


def _render(leagues, account=True):
    from flask import session

    from app import app, build_portfolio_body
    tw = sum(l["wins"] for l in leagues)
    tl = sum(l["losses"] for l in leagues)
    with app.test_request_context("/"):
        if account:
            session["account_id"] = 7
        return build_portfolio_body(
            "kaedon", leagues, leagues, 2026, num_leagues=len(leagues),
            holdings=[], nfl_exposure=[], cross_pos={}, total_wins=tw,
            total_losses=tl, total_ties=0, current_week=9,
        )


def _cards(html):
    parts = html.split("<div class='pf-lg-card")[1:]
    return ["<div class='pf-lg-card" + p for p in parts]


def test_header_is_kebab_only_no_star_no_checkbox():
    card = _cards(_render([_league()]))[0]
    header = card.split("pf-lg-meta", 1)[0]
    assert "pf-lg-menu-btn" in header
    assert "pf-lg-fav" not in card
    assert "pf-lg-default" not in card
    assert "pf-lg-default-box" not in card
    # No Default pill or Default text label on the card.
    assert ">Default<" not in card


def test_menu_wording_plain_text_no_toggle_tags():
    card = _cards(_render([_league()]))[0]
    assert ">Set favorite</button>" in card
    assert ">Set as default</button>" in card
    assert ">Remove league</button>" in card
    # No invented capabilities in the menu.
    assert "Rename team" not in card
    assert "Leave league" not in card
    # A Sleeper league has no Autopilot settings: no item at all.
    assert "Autopilot settings" not in card
    fav = _cards(_render([_league(is_favorite=True, is_default=True)]))[0]
    assert ">Remove favorite</button>" in fav
    assert ">Remove default</button>" in fav
    assert ">Set favorite</button>" not in fav


def test_folds_render_and_state_classes():
    plain = _cards(_render([_league()]))[0]
    assert "pf-fold pf-fold-fav" in plain
    assert "pf-fold pf-fold-def" in plain
    assert "is-favorite" not in plain.split(">", 1)[0]
    assert "is-default" not in plain.split(">", 1)[0]
    both = _cards(_render([_league(is_favorite=True, is_default=True)]))[0]
    opening = both.split(">", 1)[0]
    assert "is-favorite" in opening and "is-default" in opening
    assert "data-default='true'" in opening


def test_default_fold_exclusivity_at_render():
    html = _render([
        _league(league_id="1", is_default=True),
        _league(league_id="2", name="Beta League", team_name="Beta Team"),
    ])
    cards = _cards(html)
    assert sum("is-default" in c.split(">", 1)[0] for c in cards) == 1


def test_fold_on_postseason_banner_card():
    lg = _league(
        is_favorite=True, is_default=True,
        playoffs_started=True, playoff_alive=True,
        postseason_kind="winners", postseason_round_label="Round 1",
        playoff_seed=3,
    )
    card = _cards(_render([lg]))[0]
    assert "data-po-strip" in card  # the banner rendered
    assert "pf-fold pf-fold-fav" in card and "pf-fold pf-fold-def" in card
    # Folds are emitted before the strip in the card markup and stack
    # above it via CSS (z-index), so the banner cannot paint over them.
    assert card.index("pf-fold-fav") < card.index("data-po-strip")


def test_fold_css_is_absolute_overlay_above_banner():
    assert ".pf-fold{position:absolute;" in APP_PY
    assert "z-index:20" in APP_PY
    assert "pointer-events:none" in APP_PY
    assert ".pf-lg-card{position:relative;" in APP_PY
    assert ".pf-lg-card.is-favorite .pf-fold-fav{display:block;}" in APP_PY
    assert ".pf-lg-card.is-default .pf-fold-def{display:block;}" in APP_PY
    # Gold top-left, navy top-right.
    assert ".pf-fold-fav{left:0;" in APP_PY
    assert ".pf-fold-def{right:0;" in APP_PY
    assert "#122d4b" in APP_PY.split(".pf-fold-def{", 1)[1].split("}", 1)[0]


def test_no_layout_shift_contracts():
    # The strip carries standing side padding (folds never cover the
    # dot or the WK label, in either state), and the kebab tools carry
    # standing clearance from the top-right fold: neither depends on
    # the favorite/default state, so toggling cannot move any text.
    strip = APP_PY.split(".pf-lg-po-strip{display:flex;", 1)[1].split("}", 1)[0]
    assert "padding:5px 34px" in strip
    assert "margin-right:22px" in APP_PY.split(".pf-lg-tools{", 1)[1].split("}", 1)[0]
    # The team-name rule is untouched by fold state: no fold-scoped
    # name rule exists.
    assert "is-favorite .pf-lg-name" not in APP_PY
    assert "is-default .pf-lg-name" not in APP_PY


def test_autopilot_settings_item_only_on_eligible_league(monkeypatch):
    """Kaedon, 2026-12-31: Autopilot settings shows up in the kebab
    only for leagues that actually have Autopilot settings. The gate
    is the existing autopilot_surface_mode / autopilot_access path
    (usable ESPN league + PRO + stored settings), consulted by
    build_portfolio_body in the same render; every other league gets
    no item at all, not a locked or disabled one."""
    import dashboard_services.autopilot_preview as ap_preview

    def fake_mode(platform, league_id, season):
        return "auto" if (platform, str(league_id)) == ("espn", "99") else None

    monkeypatch.setattr(ap_preview, "autopilot_surface_mode", fake_mode)
    eligible = _cards(_render([
        _league(league_id="99", platform="espn", name="ESPN League",
                team_name="ESPN Team"),
    ]))[0]
    assert "Autopilot settings" in eligible
    assert "href='/espn/2026/99/autopilot'" in eligible
    assert "pf-lg-menu-ap" in eligible
    # Same account, same render conditions, non-eligible leagues:
    # Sleeper gets nothing, and an ESPN league the gate rejects too.
    sleeper = _cards(_render([_league()]))[0]
    assert "Autopilot settings" not in sleeper
    assert "pf-lg-menu-ap" not in sleeper
    espn_denied = _cards(_render([
        _league(league_id="55", platform="espn", name="ESPN League",
                team_name="ESPN Team"),
    ]))[0]
    assert "Autopilot settings" not in espn_denied


def test_kebab_wiring_uses_existing_backend_paths():
    fn = APP_PY.split("def build_portfolio_body")[1].split("\ndef ", 1)[0]
    assert "/api/my-leagues/favorite" in fn
    assert "/api/default-league" in fn
    # Default toggle clears the fold from every other card first.
    assert "querySelectorAll('.pf-lg-card.is-default')" in fn
    # Favorite toggle re-renders through the same favs() ordering, so
    # the existing starred-alive > starred-eliminated sort is preserved.
    assert "c.classList.toggle('is-favorite',on)" in fn
    assert "pf-lg-menu-fav" in fn and "pf-lg-menu-def" in fn
