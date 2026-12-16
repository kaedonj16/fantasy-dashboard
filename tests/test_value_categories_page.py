"""By Category view on the signed-in Player Rankings page.

Pins the wiring, not the classification (test_value_categories.py
covers that): the shell carries the Rankings / By Category toggle
(hidden until a snapshot loads), rankings.js carries the category
renderer fed by /api/value-categories, the endpoint serves the
snapshot and fails closed to an empty payload, and the monthly
regeneration is registered as its own cron service, NOT as a step
of the daily job (Kaedon: categories are a monthly snapshot).
"""
import pathlib

import pytest

pytest.importorskip("flask")

from dashboard_services.pages.players_page import build_players_shell

ROOT = pathlib.Path(__file__).resolve().parents[1]
RANKINGS_JS = (ROOT / "static" / "rankings.js").read_text()
RENDER_YAML = (ROOT / "render.yaml").read_text()
CRON_DAILY = (ROOT / "cron_daily.py").read_text()


def test_shell_carries_the_view_toggle_hidden_by_default():
    shell = build_players_shell()
    assert 'id="prViewToggleRow"' in shell
    # Fail closed in the markup itself: the toggle row starts hidden
    # and rankings.js reveals it only with a snapshot in hand.
    assert 'id="prViewToggleRow" style="display:none;"' in shell
    assert 'data-view="rankings"' in shell
    assert 'data-view="categories"' in shell
    assert "prSetViewMode('rankings')" in shell
    assert "prSetViewMode('categories')" in shell
    # Category sections use one shared card template + sticky titles.
    assert ".pr-cat-card" in shell
    assert ".pr-cat-head" in shell
    assert "position: sticky" in shell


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
