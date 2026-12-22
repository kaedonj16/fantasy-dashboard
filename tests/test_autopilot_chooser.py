"""Autopilot league chooser (Kaedon, 2026-12-21).

The entry gate is split by reason: PRO status (account_has_pro) and
the account's usable ESPN leagues (usable_espn_leagues, no PRO in it)
feed autopilot_entry_state, and the Weekly dropdown, the phone More
sheet, and direct Autopilot landings all apply the same count rules:

- 2+ usable ESPN leagues: chooser always (even from an ESPN league).
- Exactly 1: PRO goes straight to it, non-PRO gets the paywall.
- 0: chooser Add state (link flow for PRO; paywall listing both
  steps for non-PRO).

autopilot_access itself is untouched: execution paths keep using it.
"""
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
SEASON = 2026


def _lg(lid, name="ESPN League", team=""):
    return {"platform": "espn", "league_id": lid, "season": SEASON,
            "name": name, "team_name": team}


def _state(is_pro, leagues, signed_in=True):
    return {"signed_in": signed_in, "is_pro": is_pro, "leagues": leagues,
            "count": len(leagues),
            "current_usable": False}


# ── Split-gate helpers ───────────────────────────────────────────────

def test_entry_state_matrix(monkeypatch):
    from dashboard_services import autopilot_preview as pv

    for is_pro in (True, False):
        for leagues in ([], [_lg("E1")], [_lg("E1"), _lg("E2")]):
            monkeypatch.setattr(pv, "account_has_pro",
                                lambda *a, _p=is_pro: _p)
            monkeypatch.setattr(pv, "usable_espn_leagues",
                                lambda *a, _l=leagues: _l)
            st = pv.autopilot_entry_state(42, "sleeper", "S1", SEASON)
            assert st["is_pro"] is is_pro
            assert st["count"] == len(leagues)
            assert st["signed_in"] is True


def test_entry_state_signed_out_and_current_usable(monkeypatch):
    from dashboard_services import autopilot_preview as pv

    st = pv.autopilot_entry_state(None, "sleeper", "S1", SEASON)
    assert st == {"signed_in": False, "is_pro": False, "leagues": [],
                  "count": 0, "current_usable": False}
    monkeypatch.setattr(pv, "account_has_pro", lambda *a: True)
    monkeypatch.setattr(pv, "usable_espn_leagues",
                        lambda *a: [_lg("E1"), _lg("E2")])
    st = pv.autopilot_entry_state(42, "espn", "E2", SEASON)
    assert st["current_usable"] is True


def test_usable_espn_leagues_has_no_pro_gate(monkeypatch):
    from dashboard_services import autopilot_preview as pv

    rows = [
        {"platform": "espn", "league_id": "E1", "season": SEASON,
         "name": "Alpha", "team_id": 3},
        {"platform": "espn", "league_id": "E1", "season": SEASON,
         "name": "Alpha", "team_id": 3},
        {"platform": "espn", "league_id": "E2", "season": SEASON - 1,
         "name": "Old Season", "team_id": 1},
        {"platform": "sleeper", "league_id": "S1", "season": SEASON,
         "name": "Sleeper Lg", "team_id": 1},
        {"platform": "espn", "league_id": "E3", "season": SEASON,
         "name": "No Creds", "team_id": 2},
    ]
    monkeypatch.setattr(
        "dashboard_services.accounts.list_user_leagues", lambda aid: rows)
    monkeypatch.setattr(
        pv, "league_is_autopilot_usable",
        lambda aid, p, lid, s: lid == "E1")
    monkeypatch.setattr(pv, "_team_name_from_warm_ctx", lambda *a: "My Team")
    # PRO must not be consulted at all by the enumeration.
    monkeypatch.setattr(
        pv, "account_has_pro",
        lambda *a: (_ for _ in ()).throw(AssertionError("PRO consulted")))
    out = pv.usable_espn_leagues(42, SEASON)
    assert [lg["league_id"] for lg in out] == ["E1"]
    assert out[0]["name"] == "Alpha"
    assert out[0]["team_name"] == "My Team"


# ── Chooser template ─────────────────────────────────────────────────

def test_chooser_two_leagues_pro():
    from dashboard_services.autopilot_chooser import chooser_html

    html = chooser_html(
        _state(True, [_lg("E1", "Alpha", "Team A"), _lg("E2", "Beta")]),
        origin=("sleeper", SEASON, "S1"), variant="popover", hidden=True)
    assert "Autopilot is ESPN only" in html
    assert "PRO · ESPN" not in html
    assert 'data-ap-mode="go"' in html
    assert "Choose a league" in html
    assert "Alpha · Team A" in html
    assert "/espn/2026/E1/autopilot?ap_from=sleeper%2F2026%2FS1" in html
    assert "/espn/2026/E2/autopilot" in html


def test_chooser_two_leagues_not_pro():
    from dashboard_services.autopilot_chooser import chooser_html

    html = chooser_html(
        _state(False, [_lg("E1"), _lg("E2")]),
        origin=("espn", SEASON, "E1"), variant="popover", hidden=True)
    assert "Autopilot is PRO · ESPN only" in html
    assert 'data-ap-mode="paywall"' in html


def test_chooser_zero_leagues_pro_add_goes_to_link_flow():
    from dashboard_services.autopilot_chooser import chooser_html

    html = chooser_html(_state(True, []), origin=("sleeper", SEASON, "S1"))
    assert "No ESPN leagues connected." in html
    assert "Add an ESPN league" in html
    assert "openLinkModal" in html
    assert "showPaywall" not in html


def test_chooser_zero_leagues_not_pro_paywall_lists_both_steps():
    from dashboard_services.autopilot_chooser import chooser_html

    html = chooser_html(_state(False, []), origin=("sleeper", SEASON, "S1"))
    assert "No ESPN leagues connected." in html
    assert "showPaywall('autopilot',{steps:['Add an ESPN league','Upgrade to PRO']})" in html


def test_parse_ap_from():
    from dashboard_services.autopilot_chooser import parse_ap_from

    assert parse_ap_from("sleeper/2026/S1") == ("sleeper", 2026, "S1")
    assert parse_ap_from("espn/2026/E1") == ("espn", 2026, "E1")
    assert parse_ap_from("") is None
    assert parse_ap_from(None) is None
    assert parse_ap_from("bogus/2026/X") is None
    assert parse_ap_from("sleeper/xx/S1") is None
    assert parse_ap_from("sleeper/2026") is None


def test_paywall_supports_steps():
    js = (ROOT / "static" / "paywall.js").read_text(encoding="utf-8")
    assert "opts.steps" in js and "paywall-steps" in js
    css = (ROOT / "static" / "paywall.css").read_text(encoding="utf-8")
    assert ".paywall-steps" in css


def test_chooser_css_shared_and_no_banned_radius():
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".ap-chooser {" in css
    assert ".ap-chooser-select" in css
    assert ".ap-chooser-page" in css
    block = css[css.index(".ap-chooser {"):css.index("button.br-sheet-link {")]
    assert "999px" not in block
    assert "var(--radius" in block


def test_chooser_overlay_never_in_nav_flow():
    # Kaedon (2026-12-21): the inline chooser widened the whole Weekly
    # dropdown and shifted it. The popover/sheet variants must be
    # absolutely positioned overlays anchored to the toggle row, inset
    # to their container's width, and nothing in the chooser block may
    # force a minimum width on the menu.
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    block = css[css.index(".ap-chooser-anchor {"):css.index("button.br-sheet-link {")]
    assert "min-width" not in block
    overlay = block[block.index(".ap-chooser-popover,"):]
    assert "position: absolute" in overlay
    assert "left: 8px" in overlay and "right: 8px" in overlay
    anchor = block[:block.index(".ap-chooser {")]
    assert "position: relative" in anchor and "display: block" in anchor


# ── Nav matrix (desktop dropdown + phone sheet) ──────────────────────

@pytest.fixture()
def nav_env(monkeypatch):
    import app

    monkeypatch.setattr(
        app, "get_nfl_state",
        lambda: {"season": "2026", "season_type": "reg", "week": 4})
    monkeypatch.setattr(app, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: True)
    monkeypatch.setattr(app, "_games_live_or_imminent", lambda *a, **k: False)
    monkeypatch.setattr(app, "_breakouts_are_new", lambda: False)
    monkeypatch.setattr(app, "_nav_show_keeper", lambda *a, **k: True)
    monkeypatch.setattr(app, "_nav_is_best_ball", lambda *a, **k: False)
    return app


def _patch_state(monkeypatch, state):
    monkeypatch.setattr(
        "dashboard_services.autopilot_preview.autopilot_entry_state",
        lambda *a, **k: state)


def _nav(app, platform="sleeper", league_id="S1"):
    with app.app.test_request_context(f"/{platform}/2026/{league_id}/dashboard"):
        app.session["account_id"] = 42
        html = app.build_nav(league_id, "dashboard", platform, 2026)
    # The chooser block nests divs inside the menu, so a non-greedy
    # first-</div> match would truncate it; take a window instead.
    start = html.index("id='weeklyNavMenu'")
    return html[start:start + 6000]


def _sheet_panel(app, platform="sleeper", league_id="S1"):
    with app.app.test_request_context(f"/{platform}/2026/{league_id}/dashboard"):
        app.session["account_id"] = 42
        html = app._mobile_nav("dashboard", league_id, platform, 2026)
    start = html.index("data-br-sheet-panel='weekly'")
    return html[start:html.index("</section>", start)]


def test_nav_pro_sleeper_two_leagues_gets_chooser(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(True, [_lg("E1"), _lg("E2")]))
    menu = _nav(nav_env)
    assert "data-ap-chooser-toggle" in menu
    assert "Autopilot is ESPN only" in menu
    assert "data-ap-chooser-select" in menu
    assert "showPaywall('autopilot')" not in menu
    # The toggle and chooser share one anchor span, and the chooser is
    # the overlay variant: it floats over the items below the row
    # instead of sitting in the menu's flow.
    assert "ap-chooser-anchor" in menu
    assert "ap-chooser-popover" in menu
    assert menu.index("ap-chooser-anchor") < menu.index("data-ap-chooser-toggle")
    assert menu.index("data-ap-chooser-toggle") < menu.index("ap-chooser-popover")
    # Same slot and size as before: after Lineup Lab, before Opponent Scout.
    assert menu.index("Lineup Lab") < menu.index("Autopilot") < menu.index("Opponent Scout")


def test_nav_pro_espn_current_two_leagues_still_chooser(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(True, [_lg("E1"), _lg("E2")]))
    menu = _nav(nav_env, platform="espn", league_id="E1")
    assert "data-ap-chooser-toggle" in menu
    assert "data-ap-chooser-select" in menu


def test_nav_not_pro_two_leagues_chooser_paywall_mode(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(False, [_lg("E1"), _lg("E2")]))
    menu = _nav(nav_env)
    assert "Autopilot is PRO · ESPN only" in menu
    assert 'data-ap-mode="paywall"' in menu


def test_nav_pro_one_other_league_direct_item(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(True, [_lg("E1")]))
    menu = _nav(nav_env)
    assert "data-ap-chooser-toggle" not in menu
    assert "/espn/2026/E1/autopilot?ap_from=sleeper%2F2026%2FS1" in menu
    assert "showPaywall('autopilot')" not in menu


def test_nav_pro_one_current_league_direct_item(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(True, [_lg("E1")]))
    menu = _nav(nav_env, platform="espn", league_id="E1")
    assert "data-ap-chooser-toggle" not in menu
    assert "/espn/2026/E1/autopilot" in menu
    assert "ap_from" not in menu


def test_nav_not_pro_one_league_paywall_item(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(False, [_lg("E1")]))
    menu = _nav(nav_env)
    assert "showPaywall('autopilot')" in menu
    assert "data-ap-chooser" not in menu
    assert "/autopilot" not in menu


def test_nav_pro_zero_leagues_add_state(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(True, []))
    menu = _nav(nav_env)
    assert "No ESPN leagues connected." in menu
    assert "openLinkModal" in menu


def test_nav_not_pro_zero_leagues_steps_state(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(False, []))
    menu = _nav(nav_env)
    assert "Autopilot is PRO · ESPN only" in menu
    assert "steps:['Add an ESPN league','Upgrade to PRO']" in menu


def test_nav_signed_out_paywall_item(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(False, [], signed_in=False))
    menu = _nav(nav_env)
    assert "showPaywall('autopilot')" in menu
    assert "data-ap-chooser" not in menu


def test_sheet_pro_sleeper_two_leagues_gets_chooser(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(True, [_lg("E1"), _lg("E2")]))
    panel = _sheet_panel(nav_env)
    assert "data-ap-chooser-toggle" in panel
    assert "data-ap-chooser-select" in panel
    # Same overlay principle as the desktop menu: anchor span plus the
    # sheet overlay variant, never an in-flow block in the panel.
    assert "ap-chooser-anchor" in panel
    assert "ap-chooser-sheet" in panel
    assert "showPaywall('autopilot')" not in panel
    assert panel.index("Lineup Lab") < panel.index("Autopilot") < panel.index("Opponent Scout")


def test_sheet_not_pro_one_league_locked_row(nav_env, monkeypatch):
    _patch_state(monkeypatch, _state(False, [_lg("E1")]))
    panel = _sheet_panel(nav_env)
    assert "showPaywall('autopilot')" in panel
    assert "br-sheet-locked" in panel
    assert "data-ap-chooser" not in panel


# ── Direct landing (page state) ──────────────────────────────────────

@pytest.fixture()
def route_env(monkeypatch):
    import app
    from dashboard_services import autopilot_preview as pv

    monkeypatch.setattr(pv, "autopilot_access", lambda *a: False)
    monkeypatch.setattr(app, "render_page",
                        lambda *a, **k: a[3] if len(a) > 3 else "")
    return app


def _client(app, account_id=42):
    client = app.app.test_client()
    if account_id is not None:
        with client.session_transaction() as sess:
            sess["account_id"] = account_id
    return client


def test_landing_pro_sleeper_two_leagues_chooser_page(route_env, monkeypatch):
    from dashboard_services import autopilot_preview as pv
    monkeypatch.setattr(pv, "autopilot_entry_state",
                        lambda *a: _state(True, [_lg("E1"), _lg("E2")]))
    resp = _client(route_env).get("/sleeper/2026/S1/autopilot")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "ap-chooser-page" in body and "Autopilot is ESPN only" in body


def test_landing_pro_one_other_league_redirects(route_env, monkeypatch):
    from dashboard_services import autopilot_preview as pv
    monkeypatch.setattr(pv, "autopilot_entry_state",
                        lambda *a: _state(True, [_lg("E1")]))
    resp = _client(route_env).get("/sleeper/2026/S1/autopilot")
    assert resp.status_code == 302
    assert "/espn/2026/E1/autopilot" in resp.headers["Location"]
    assert "ap_from=sleeper%2F2026%2FS1" in resp.headers["Location"]


def test_landing_pro_zero_leagues_add_page(route_env, monkeypatch):
    from dashboard_services import autopilot_preview as pv
    monkeypatch.setattr(pv, "autopilot_entry_state",
                        lambda *a: _state(True, []))
    resp = _client(route_env).get("/sleeper/2026/S1/autopilot")
    assert resp.status_code == 200
    assert "No ESPN leagues connected." in resp.get_data(as_text=True)


def test_landing_not_pro_espn_single_current_stays_404(route_env, monkeypatch):
    from dashboard_services import autopilot_preview as pv
    monkeypatch.setattr(pv, "autopilot_entry_state",
                        lambda *a: _state(False, [_lg("E1")]))
    resp = _client(route_env).get("/espn/2026/E1/autopilot")
    assert resp.status_code == 404


def test_landing_signed_out_404(route_env, monkeypatch):
    from dashboard_services import autopilot_preview as pv
    monkeypatch.setattr(pv, "autopilot_entry_state",
                        lambda *a: _state(True, [_lg("E1"), _lg("E2")]))
    resp = _client(route_env, account_id=None).get("/sleeper/2026/S1/autopilot")
    assert resp.status_code == 404
