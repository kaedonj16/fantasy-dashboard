"""By Category view on the signed-in Player Rankings page.

Pins the wiring, not the classification (test_value_categories.py
covers that): the shell carries the Rankings / By Category toggle
(Dynasty only, as #3688 built it, but rendered immediately in
Dynasty mode instead of waiting for a snapshot, so the feature is
findable where it belongs), rankings.js carries the category
renderer fed by /api/value-categories, the category view fails
closed to an honest empty state without a snapshot, the endpoint
serves the snapshot and fails closed to an empty payload, and the
monthly regeneration is registered as its own cron service, NOT
as a step of the daily job (Kaedon: categories are a monthly
snapshot).
"""
import pathlib

import pytest

pytest.importorskip("flask")

from dashboard_services.pages.players_page import build_players_shell

ROOT = pathlib.Path(__file__).resolve().parents[1]
RANKINGS_JS = (ROOT / "static" / "rankings.js").read_text()
RENDER_YAML = (ROOT / "render.yaml").read_text()
CRON_DAILY = (ROOT / "cron_daily.py").read_text()


def test_shell_carries_the_view_toggle_rendered_not_snapshot_gated():
    shell = build_players_shell()
    assert 'id="prViewToggleRow"' in shell
    # The toggle renders immediately (Kaedon, 2026-12-16): it no
    # longer starts hidden waiting for a snapshot to reveal it.
    # rankings.js scopes the row to Dynasty mode instead.
    assert 'id="prViewToggleRow" style="display:none;"' not in shell
    assert 'data-view="rankings"' in shell
    assert 'data-view="categories"' in shell
    assert "prSetViewMode('rankings')" in shell
    assert "prSetViewMode('categories')" in shell
    # Category sections use one shared card template + sticky titles.
    assert ".pr-cat-card" in shell
    assert ".pr-cat-head" in shell
    assert "position: sticky" in shell


def test_view_toggle_is_dynasty_only_and_the_view_fails_closed():
    # Dynasty only (Kaedon correction, 2026-12-16): the sync shows
    # the toggle in Dynasty whether or not a snapshot has loaded,
    # and hides it in Redraft / ROS. No mode-switching anywhere:
    # prSetViewMode never touches the scoring type.
    start = RANKINGS_JS.index("function prSyncViewToggle()")
    body = RANKINGS_JS[start:start + 700]
    assert "prScoringType === 'dynasty') ? 'flex' : 'none'" in body
    assert "prCategories" not in body.split("prCatSnapshot")[0]
    start = RANKINGS_JS.index("function prSetViewMode(mode)")
    body = RANKINGS_JS[start:start + 900]
    assert "prSetScoringType" not in body
    # Without a snapshot the category view fails closed to an honest
    # empty state, and the render routes to it.
    assert "function prRenderCategoriesEmpty()" in RANKINGS_JS
    assert "No category snapshot yet" in RANKINGS_JS
    assert "else prRenderCategoriesEmpty();" in RANKINGS_JS


def test_pick_cards_have_a_real_ticket_graphic():
    # The icon system is PNG-based (icons.css, merged into
    # dashboard.css): an fa- class with no mapping renders as a
    # blank 1em box, which is exactly how the pick panel shipped
    # empty on the live page (Kaedon, 2026-12-16). fa-ticket needs
    # its mapping AND its PNG asset, or the panel is an empty box
    # again.
    icons_css = (ROOT / "static" / "icons.css").read_text()
    assert ".fa-ticket" in icons_css
    assert "images/ticket-solid.png" in icons_css
    assert (ROOT / "static" / "images" / "ticket-solid.png").exists()
    dashboard_css = (ROOT / "static" / "dashboard.css").read_text()
    assert ".fa-ticket" in dashboard_css  # merged copy is in sync


def test_category_mode_hides_the_sort_chip_not_the_position_chips():
    # Compact controls (2026-12-16): the Sort chip replaced the sliding
    # sort pill, so the category-mode hide rule names the chip (and its
    # menu); the position chips stay live in category mode.
    shell = build_players_shell()
    assert ".pr-cat-mode #prSortChip," in shell
    assert ".pr-cat-mode #prSortMenu," in shell
    assert "#prSortToggle" not in shell


def test_rankings_js_renders_categories_from_the_snapshot_endpoint():
    assert "fetch('/api/value-categories'" in RANKINGS_JS
    assert "function prSetViewMode(mode)" in RANKINGS_JS
    assert "function prRenderCategories()" in RANKINGS_JS
    assert "function prCategoryCardHTML(p)" in RANKINGS_JS
    for cat in ("Blue Chip", "Centerpiece", "On the Rise", "Next Wave",
                "Locked-In Starter", "Final Window", "Fading Star",
                "Fading Asset", "Reliable Depth", "Next Man Up", "Stash",
                "Roster Fringe"):
        assert f"'{cat}'" in RANKINGS_JS or f'"{cat}"' in RANKINGS_JS
    # Cards open the real production player modal; picks do not.
    assert "openPlayerModal(p.id" in RANKINGS_JS
    # No initials disc on category cards.
    assert "function prCatImgFallback(img)" in RANKINGS_JS


def test_categories_endpoint_serves_snapshot_and_fails_closed(monkeypatch):
    from flask import Flask

    from dashboard_services import value_categories as vc
    from routes.players_bp import players_bp

    app = Flask(__name__)
    app.register_blueprint(players_bp)
    client = app.test_client()

    monkeypatch.setattr(vc, "get_value_categories", lambda: {})
    resp = client.get("/api/value-categories")
    assert resp.status_code == 200
    assert resp.get_json() == {"snapshot_date": None, "categories": {}}

    monkeypatch.setattr(
        vc, "get_value_categories",
        lambda: {"snapshot_date": "2026-12-01",
                 "categories": {"9221": "Blue Chip",
                                "2027_1_early": "Blue Chip"}})
    resp = client.get("/api/value-categories")
    assert resp.get_json() == {
        "snapshot_date": "2026-12-01",
        "categories": {"9221": "Blue Chip", "2027_1_early": "Blue Chip"},
    }


def test_monthly_cron_registered_and_not_in_the_daily_job():
    assert "name: value-category-snapshot" in RENDER_YAML
    assert 'schedule: "0 14 1 * *"' in RENDER_YAML
    assert "python -m data_building.build_value_categories" in RENDER_YAML
    assert "build_value_categories" not in CRON_DAILY
