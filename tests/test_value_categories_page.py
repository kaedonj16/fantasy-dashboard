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
    assert "prScoringType === 'dynasty'" in body
    assert "isDynasty ? 'flex' : 'none'" in body
    assert "prCategories" not in body.split("prCatSnapshot")[0]
    start = RANKINGS_JS.index("function prSetViewMode(mode)")
    body = RANKINGS_JS[start:start + 900]
    assert "prSetScoringType" not in body
    # Without a snapshot the category view fails closed to an honest
    # empty state, and the render routes to it.
    assert "function prRenderCategoriesEmpty()" in RANKINGS_JS
    assert "No category snapshot yet" in RANKINGS_JS
    assert "else prRenderCategoriesEmpty();" in RANKINGS_JS


def test_snapshot_subscript_is_the_one_date_element_and_is_honest():
    # Kaedon (2026-12-17): the page's one snapshot date element is
    # #prCatSnapshot in the view-toggle row, reworded and restyled
    # as a small muted subscript reading "Categories as of Dec 16,
    # 2026" (human-readable, not the raw ISO date, and not the old
    # full-size "Snapshot <iso>" label). No second date element.
    shell = build_players_shell()
    assert shell.count('id="prCatSnapshot"') == 1
    assert 'class="pr-cat-snapshot" id="prCatSnapshot"' in shell
    assert ".pr-cat-snapshot" in shell
    assert "font-size: 11.5px" in shell.split(".pr-cat-snapshot", 1)[1].split("}", 1)[0]
    assert "var(--text-muted)" in shell.split(".pr-cat-snapshot", 1)[1].split("}", 1)[0]
    # The JS formats the ISO snapshot date human-readably and only
    # shows the subscript in category mode with a date AND a
    # non-empty snapshot; otherwise it stays empty and hidden.
    assert "function prFormatSnapshotDate(iso)" in RANKINGS_JS
    assert "'Snapshot ' + prCategoriesDate" not in RANKINGS_JS
    start = RANKINGS_JS.index("function prSyncViewToggle()")
    body = RANKINGS_JS[start:start + 1600]
    assert "'Categories as of ' + prFormatSnapshotDate(prCategoriesDate)" in body
    assert "Object.keys(prCategories).length > 0" in body
    assert "prViewMode === 'categories'" in body


def test_category_palette_is_one_shared_token_set():
    # Kaedon (2026-12-17): one color per category, defined ONCE in
    # the shared stylesheet (dashboard.css) as --cat-* tokens plus
    # .cat-fill-* classes, so the By Category headers and the player
    # modal's Category panel can never drift apart. Bands: blues on
    # top, greens rising, warm for locked-in/final window, reds
    # fading, grays and violet for depth/stash/fringe.
    dashboard_css = (ROOT / "static" / "dashboard.css").read_text()
    expected = {
        "blue-chip": "#0284c7", "centerpiece": "#2563eb",
        "on-the-rise": "#059669", "next-wave": "#0891b2",
        "locked-in-starter": "#122d4b", "final-window": "#d97706",
        "fading-star": "#dc2626", "fading-asset": "#881337",
        "reliable-depth": "#64748b", "next-man-up": "#7c3aed",
        "stash": "#c026d3", "roster-fringe": "#9ca3af",
    }
    for slug, hexval in expected.items():
        assert f"--cat-{slug}: {hexval};" in dashboard_css
        assert f".cat-fill-{slug} {{ background: var(--cat-{slug}); color: #fff; }}" in dashboard_css
    # Section headers carry the fill: rankings.js slugs the category
    # name onto the head, and the page CSS rides white text on it.
    assert "PR_CATEGORY_SLUG" in RANKINGS_JS
    assert "PR_CATEGORY_SLUG[cat]" in RANKINGS_JS
    assert "cat-fill-" in RANKINGS_JS
    shell = build_players_shell()
    assert '.pr-cat-head[class*="cat-fill-"]' in shell
    # The filled head is a rounded bar (Kaedon design call,
    # 2026-12-17): site radius token, restored horizontal padding,
    # never a flush boxy block and never the banned pill radius.
    head_rule = shell.split('.pr-cat-head[class*="cat-fill-"] {', 1)[1].split("}", 1)[0]
    assert "border-radius: var(--radius);" in head_rule
    assert "padding: 10px 12px 8px;" in head_rule
    assert "999px" not in head_rule
    # The filled bar carries no bottom border, and the base head rule
    # must NOT paint a background: this page's style block lands after
    # dashboard.css, so an equal-specificity background on .pr-cat-head
    # beat the .cat-fill-* fill and left white text on a white bar
    # (blank heads, Kaedon screenshot 2026-12-17). The card-bg sticky
    # backdrop is scoped to unfilled heads only.
    assert "border-bottom: none;" in head_rule
    base_rule = shell.split(".pr-cat-head {", 1)[1].split("}", 1)[0]
    assert "background:" not in base_rule
    assert '.pr-cat-head:not([class*="cat-fill-"]) { background: var(--card-bg); }' in shell
    # Banned pill radius never rides along in the shared stylesheet.
    assert "border-radius: 999px" not in dashboard_css


def test_modal_and_payloads_surface_the_category_not_profiles():
    # Kaedon unification (2026-12-17): the player-details payload
    # carries the category from the SAME snapshot accessor as
    # /api/value-categories, and the league-players attach puts the
    # category (never an old profile primary) in the vp fields.
    app_py = (ROOT / "app.py").read_text()
    details = app_py.split("api_player_details", 1)[1] if "api_player_details" in app_py else app_py
    assert "get_value_categories" in app_py
    assert '"value_category": _value_category' in app_py
    assert '"value_trait": _value_trait' in app_py
    assert '"p": _cat' in app_py
    # The old per-format profile payload is gone from player-details.
    assert '"value_profiles": _value_profiles' not in app_py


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
