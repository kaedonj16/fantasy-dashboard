"""Nav dropdown reorganization contract (2026-11-02, Research reorg 2026-12-14).

The league Weekly dropdown (and its mobile More-sheet panel) is grouped
into Play and Review with ScoreZone second. Stats is renamed Research
(NFL Team Rankings, Advanced Metrics, Breakout Engine) on every surface;
Players keeps only Player Rankings, Top Movers, Compare Players and
Prospect Rankings; the old Stats league pages (Awards, Graphs, League
History) live under League's History group. The guest nav gains its own
Research dropdown/panel, and Research pages light no guest dock tab (the
guest dock has no Research tab). The mobile dock tabs do not change.
"""
import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


@pytest.fixture()
def nav_env(monkeypatch):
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


def _clean(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Strip trailing badge text (PRO / NEW) from item labels.
    while text.endswith(" PRO") or text.endswith(" NEW"):
        text = text.rsplit(" ", 1)[0]
    return text


def _menu_tokens(html, menu_id):
    """Ordered (kind, label) tokens for one desktop dropdown menu.

    kind is "header" for a group header span, "item" for a link.
    """
    menu = re.search(rf"id='{menu_id}'.*?</div>", html, re.S)
    assert menu, f"{menu_id} not rendered"
    tokens = []
    for m in re.finditer(
        r"<span class='nav-pill-dropdown-header'>([^<]+)</span>"
        r"|<a class='nav-pill-dropdown-item[^']*'[^>]*>(.*?)</a>",
        menu.group(0), re.S,
    ):
        if m.group(1) is not None:
            tokens.append(("header", m.group(1)))
        else:
            tokens.append(("item", _clean(m.group(2))))
    return tokens


def _panel_tokens(html, panel):
    """Ordered (kind, label) tokens for one mobile More-sheet panel.

    kind is "label" for a group label row, "link" for a sheet link.
    """
    start = html.index(f"data-br-sheet-panel='{panel}'")
    panel_html = html[start:html.index("</section>", start)]
    tokens = []
    for m in re.finditer(
        r"<div class='br-sheet-group-label'>([^<]+)</div>"
        r"|<a class='br-sheet-link[^']*'[^>]*>.*?<span>([^<]+)</span>",
        panel_html, re.S,
    ):
        if m.group(1) is not None:
            tokens.append(("label", m.group(1)))
        else:
            tokens.append(("link", m.group(2)))
    return tokens


def _league_nav(nav_env, active="dashboard"):
    app = nav_env
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        app.session["account_id"] = 42
        return app.build_nav("L", active, "sleeper", 2026)


def _league_sheet(nav_env, active="dashboard"):
    app = nav_env
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        app.session["account_id"] = 42
        return app._mobile_nav(active, "L", "sleeper", 2026)


WEEKLY_DESKTOP = [
    ("header", "Play"),
    ("item", "Matchups"),
    ("item", "ScoreZone"),
    ("item", "Waivers & Start/Sit"),
    ("item", "Lineup Lab"),
    ("item", "Opponent Scout"),
    ("item", "Schedule Rankings"),
    ("header", "Review"),
    ("item", "Weekly Recap"),
    ("item", "Lineup Efficiency"),
]

WEEKLY_SHEET = [
    ("label", "Play"),
    ("link", "Matchups"),
    ("link", "ScoreZone"),
    ("link", "Waivers & Start/Sit"),
    ("link", "Lineup Lab"),
    ("link", "Opponent Scout"),
    ("link", "Schedule Rankings"),
    ("label", "Review"),
    ("link", "Weekly Recap"),
    ("link", "Lineup Efficiency"),
]

PLAYERS_ORDER = [
    "Player Rankings", "Top Movers", "Compare Players", "Prospect Rankings",
]

RESEARCH_ORDER = ["NFL Team Rankings", "Advanced Metrics", "Breakout Engine", "Strategy Guides"]

LEAGUE_DESKTOP = [
    ("item", "Standings"), ("item", "Teams"), ("item", "Activity"),
    ("item", "League Health"), ("header", "History"), ("item", "Awards"),
    ("item", "Graphs"), ("item", "League History"),
]

LEAGUE_SHEET = [
    ("link", "Standings"), ("link", "Teams"), ("link", "Activity"),
    ("link", "League Health"), ("label", "History"), ("link", "Awards"),
    ("link", "Graphs"), ("link", "League History"),
]


def test_desktop_weekly_grouped_play_then_review(nav_env):
    html = _league_nav(nav_env)
    assert _menu_tokens(html, "weeklyNavMenu") == WEEKLY_DESKTOP


def test_sheet_weekly_grouped_play_then_review(nav_env):
    html = _league_sheet(nav_env)
    assert _panel_tokens(html, "weekly") == WEEKLY_SHEET


def test_desktop_weekly_best_ball_keeps_groups_without_lab(nav_env, monkeypatch):
    monkeypatch.setattr(nav_env, "_nav_is_best_ball", lambda *a, **k: True)
    tokens = _menu_tokens(_league_nav(nav_env), "weeklyNavMenu")
    labels = [label for _kind, label in tokens]
    assert ("header", "Play") in tokens and ("header", "Review") in tokens
    assert "Waivers" in labels and "Waivers & Start/Sit" not in labels
    assert "Lineup Lab" not in labels
    assert labels.index("ScoreZone") == 2  # header, Matchups, ScoreZone


def test_sheet_weekly_best_ball_keeps_groups_without_lab(nav_env, monkeypatch):
    monkeypatch.setattr(nav_env, "_nav_is_best_ball", lambda *a, **k: True)
    tokens = _panel_tokens(_league_sheet(nav_env), "weekly")
    labels = [label for _kind, label in tokens]
    assert ("label", "Play") in tokens and ("label", "Review") in tokens
    assert "Waivers" in labels and "Waivers & Start/Sit" not in labels
    assert "Lineup Lab" not in labels


def test_desktop_players_slimmed(nav_env):
    html = _league_nav(nav_env)
    tokens = _menu_tokens(html, "playersNavMenu")
    assert [label for _kind, label in tokens] == PLAYERS_ORDER
    assert all(kind == "item" for kind, _label in tokens)


def test_sheet_players_slimmed(nav_env):
    html = _league_sheet(nav_env)
    tokens = _panel_tokens(html, "players")
    assert [label for _kind, label in tokens] == PLAYERS_ORDER


def test_desktop_research_contents(nav_env):
    html = _league_nav(nav_env)
    tokens = _menu_tokens(html, "researchNavMenu")
    assert [label for _kind, label in tokens] == RESEARCH_ORDER
    assert "statsNavMenu" not in html


def test_sheet_research_contents(nav_env):
    html = _league_sheet(nav_env)
    tokens = _panel_tokens(html, "research")
    assert [label for _kind, label in tokens] == RESEARCH_ORDER
    assert "data-br-sheet-target='research'" in html
    assert "data-br-sheet-target='stats'" not in html


def test_desktop_league_history_group(nav_env):
    html = _league_nav(nav_env)
    assert _menu_tokens(html, "teamsNavMenu") == LEAGUE_DESKTOP


def test_sheet_league_history_group(nav_env):
    html = _league_sheet(nav_env)
    assert _panel_tokens(html, "league") == LEAGUE_SHEET


def test_research_pages_light_research_pill_in_league_nav(nav_env):
    for active in ("nfl-teams", "advanced-metrics", "breakouts", "guides"):
        html = _league_nav(nav_env, active=active)
        assert "class='nav-pill active' id='researchNavBtn'" in html
        assert "class='nav-pill active' id='playersNavBtn'" not in html


def test_history_pages_light_league_pill_in_league_nav(nav_env):
    for active in ("awards", "graphs", "history"):
        html = _league_nav(nav_env, active=active)
        assert "class='nav-pill active' id='teamsNavBtn'" in html


def _guest_nav(nav_env, active="home"):
    app = nav_env
    with app.app.test_request_context("/"):
        return app.build_nav(None, active, "sleeper", 2026)


def _guest_sheet(nav_env, active="players"):
    app = nav_env
    with app.app.test_request_context("/players"):
        return app._mobile_nav_guest(active)


def test_guest_desktop_players_slimmed_and_research_dropdown(nav_env):
    html = _guest_nav(nav_env)
    labels = [label for _kind, label in _menu_tokens(html, "playersNavMenu")]
    assert labels == ["Player Rankings", "Compare Players", "Top Movers", "Prospects"]
    research = [label for _kind, label in _menu_tokens(html, "researchNavMenu")]
    assert research == RESEARCH_ORDER


def test_guest_sheet_players_slimmed_and_research_panel(nav_env):
    html = _guest_sheet(nav_env)
    labels = [label for _kind, label in _panel_tokens(html, "players")]
    assert labels == ["Player Rankings", "Compare Players", "Top Movers", "Prospect Rankings"]
    research = [label for _kind, label in _panel_tokens(html, "research")]
    assert research == RESEARCH_ORDER
    assert "data-br-sheet-target='research'" in html


def test_guest_research_page_lights_research_but_no_dock_tab(nav_env):
    html = _guest_sheet(nav_env, active="breakouts")
    assert "data-br-sheet-target='research'" in html
    # No guest dock tab is active on a Research page: the dock tabs are
    # unchanged and none of them is Research.
    assert "br-tabbar-item active" not in html
    nav_html = _guest_nav(nav_env, active="breakouts")
    assert "class='nav-pill active' id='researchNavBtn'" in nav_html


def test_inseason_dock_unchanged(nav_env):
    app = nav_env
    with app.app.test_request_context("/x"):
        html = app._mobile_nav("dashboard", "L", "sleeper", 2026)
    labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", html)
    assert labels == ["Home", "Matchups", "Trades", "Teams", "More"]


def test_desktop_draft_database_lives_in_draft_dropdown(nav_env):
    html = _league_nav(nav_env)
    draft_labels = [label for _kind, label in _menu_tokens(html, "draftNavMenu")]
    assert draft_labels == [
        "Draft Room", "Cheat Sheet", "Keeper Assistant",
        "Draft History", "Draft Recap", "Draft Database",
    ]
    trade_labels = [label for _kind, label in _menu_tokens(html, "tradesNavMenu")]
    assert trade_labels == ["Trade Calculator", "Trade Hub", "Trade Database"]


def test_sheet_draft_database_lives_in_draft_panel(nav_env):
    html = _league_sheet(nav_env)
    draft_labels = [label for _kind, label in _panel_tokens(html, "draft")]
    assert draft_labels[-1] == "Draft Database"
    trade_labels = [label for _kind, label in _panel_tokens(html, "trades")]
    assert "Draft Database" not in trade_labels


def test_draft_database_page_lights_draft_pill_in_league_nav(nav_env):
    html = _league_nav(nav_env, active="draft-database")
    assert "class='nav-pill active' id='draftNavBtn'" in html
    assert "class='nav-pill active' id='tradesNavBtn'" not in html


def test_guest_desktop_draft_database_lives_in_draft_dropdown(nav_env):
    app = nav_env
    with app.app.test_request_context("/"):
        html = app.build_nav(None, "home", "sleeper", 2026)
    draft_labels = [label for _kind, label in _menu_tokens(html, "draftNavMenu")]
    assert draft_labels == [
        "Draft Room", "Cheat Sheet", "Draft History", "Draft Recap", "Draft Database",
    ]
    trade_labels = [label for _kind, label in _menu_tokens(html, "tradesNavMenu")]
    assert "Draft Database" not in trade_labels


def test_guest_sheet_draft_database_lives_in_draft_panel(nav_env):
    app = nav_env
    with app.app.test_request_context("/draft-database"):
        html = app._mobile_nav_guest("draft-database")
    draft_labels = [label for _kind, label in _panel_tokens(html, "draft")]
    assert draft_labels[-1] == "Draft Database"
    trade_labels = [label for _kind, label in _panel_tokens(html, "trades")]
    assert "Draft Database" not in trade_labels
    # The guest dock's Draft tab lights up on the Draft Database page.
    assert re.search(
        r"class='br-tabbar-item active'[^>]*href='/draft'", html)


def test_group_header_styles_exist():
    from pathlib import Path
    css = (Path(__file__).resolve().parents[1] / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".nav-pill-dropdown-header" in css
    assert ".br-sheet-group-label" in css
    # Both rules land before the merged icons section.
    marker = css.index("MERGED: icons.css")
    assert css.index(".nav-pill-dropdown-header") < marker
    assert css.index(".br-sheet-group-label") < marker


def test_changelog_announces_research_reorg():
    from tests.pin_helpers import changelog_entry
    entry = changelog_entry("Stats is now Research", "Awards, Graphs, and League History now live under League")
    assert entry["date"] == "2026-12-14"
