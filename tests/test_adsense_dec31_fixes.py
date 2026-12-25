"""AdSense Dec 31 fixes (2026-12-24): the below-the-table content depth
pass that answers the Dec 24 "Low value content" rejection.

Pins:
- ROS below-table editorial is per-position unique (was verbatim
  identical on all seven ROS pages).
- /prospects SEO section carries the full grade method (bands,
  capital-free future outlook, FAQ), not a bare table explainer.
- /metrics carries a server-rendered SEO section: explainer prose
  always, and a real leaderboard snapshot table when rows exist
  (never an empty rendered table).
- /contact prints a plain mailto address in the body copy.
- Guide pages byline the named founder (hoodiekj) and carry an
  author block.
- The Dec 24 guides exist at long-form depth and the three revised
  Oct 2 guides carry their honest 2026-12-24 updated date.
"""

import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _words(html_text: str) -> int:
    text = re.sub(r"<[^>]+>", " ", html_text)
    return len(text.split())


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


# ── ROS editorial de-duplication ────────────────────────────────────────────

def test_ros_how_to_use_is_unique_per_position():
    from dashboard_services.pages.dynasty_pages import _ros_how_to_use_html

    positions = [None, "QB", "RB", "WR", "TE", "DEF", "K"]
    blocks = [_ros_how_to_use_html("Weeks 16 to 17", p) for p in positions]
    # Every page gets a materially different block, at real depth.
    assert len(set(blocks)) == len(positions)
    for block in blocks:
        assert _words(block) >= 400, "ROS editorial thinned out"
        assert "—" not in block
        assert "{span}" not in block
        assert "Weeks 16 to 17" in block


def test_ros_bodies_carry_position_editorial():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload = {"players": {}, "window": {"start_week": 16, "end_week": 17},
               "updated": "December 24, 2026"}
    qb = build_ros_rankings_body(payload, [], position="QB")
    rb = build_ros_rankings_body(payload, [], position="RB")
    assert "Rushing is the tiebreaker" in qb
    assert "Running back rest-of-season value is a volume bet" in rb
    assert "Rushing is the tiebreaker" not in rb


# ── Prospects method section ────────────────────────────────────────────────

def test_prospects_seo_section_carries_full_method():
    from dashboard_services.pages.rookies_page import prospects_seo_section

    section = prospects_seo_section(2027)
    assert _words(section) >= 400
    for band in ("Elite", "Great", "Good", "Average", "Day 3"):
        assert band in section
    assert "future outlook" in section
    assert "draft capital" in section.lower()
    assert "—" not in section


def test_prospects_page_renders_method_section(offline_client):
    html = _html(offline_client, "/prospects")
    assert "How the" in html and "prospect rankings work" in html
    assert "Prospect grades FAQ" in html


# ── Metrics SSR section ─────────────────────────────────────────────────────

def test_metrics_seo_section_renders_rows_and_prose():
    from dashboard_services.pages.advanced_metrics_page import (
        build_metrics_seo_section)

    rows = [{"name": "Fixture Back", "position": "RB", "team": "BUF",
             "games": 12, "value": 21.5, "season": 2026}]
    section = build_metrics_seo_section(rows, 2026)
    assert "Fixture Back" in section
    assert "21.50" in section
    assert _words(section) >= 350
    assert "—" not in section


def test_metrics_seo_section_never_renders_an_empty_table():
    from dashboard_services.pages.advanced_metrics_page import (
        build_metrics_seo_section)

    section = build_metrics_seo_section([], None)
    assert "am-ssr-table" not in section
    assert "What these advanced metrics mean" in section


def test_metrics_seo_section_drops_unresolved_and_wrong_season_rows():
    # Regression (2026-12-25): the live snapshot served an unresolved
    # "Unknown" row at #1 with 211.59 expected FPTS/G and career game
    # counts. The builder must never render an unresolved row, nor a
    # row from a different season than the snapshot's.
    from dashboard_services.pages.advanced_metrics_page import (
        build_metrics_seo_section)

    rows = [
        {"name": "Unknown", "position": "WR", "team": "", "games": 1,
         "value": 211.59, "season": 2026},
        {"name": "Fixture Back", "position": "RB", "team": "BUF",
         "games": 12, "value": 21.5, "season": 2026},
        {"name": "Prior Year Back", "position": "RB", "team": "BUF",
         "games": 15, "value": 19.25, "season": 2025},
    ]
    section = build_metrics_seo_section(rows, 2026)
    assert "Fixture Back" in section
    assert "Unknown" not in section
    assert "211.59" not in section
    assert "Prior Year Back" not in section


# ── Metrics leaderboard read: unresolved rows + season scoping ─────────────
# SQLite-backed fake conn, the same pattern as test_am_last_n_games.py:
# the builders speak psycopg (%s params, ::float casts); translating both
# lets the real generated SQL run against an in-memory SQLite database.

import contextlib
import sqlite3


class _SqliteConn:
    def __init__(self, db):
        self._db = db
        self._cur = None

    def execute(self, sql, params=()):
        sql = sql.replace("%s", "?").replace("::float", "")
        self._cur = self._db.execute(sql, tuple(params))
        return self

    def fetchall(self):
        return self._cur.fetchall()

    def fetchone(self):
        return self._cur.fetchone()


def _derived_db():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE player_weekly_advanced_metrics (player_id TEXT,"
        " season INT, week INT, position TEXT, expected_ppr REAL,"
        " ppr_over_expected REAL, w_dropbacks REAL, w_pass_att REAL,"
        " w_carries REAL, w_targets REAL, w_receptions REAL)")
    db.execute(
        "CREATE TABLE player_weekly_metrics (player_id TEXT, season INT,"
        " week INT, position TEXT)")
    # Player 1001 (resolves in the index): 2 games in 2026 with 40 total
    # expected PPR (20.0/G), 3 games in 2025 with 270 (90.0/G). A career
    # sum would read 62.0/G over 5 games.
    for wk, xfp in ((1, 30.0), (2, 10.0)):
        db.execute("INSERT INTO player_weekly_advanced_metrics VALUES"
                   " ('1001', 2026, ?, 'RB', ?, 1.0, 0, 0, 10, 5, 4)",
                   (wk, xfp))
        db.execute("INSERT INTO player_weekly_metrics VALUES"
                   " ('1001', 2026, ?, 'RB')", (wk,))
    for wk in (1, 2, 3):
        db.execute("INSERT INTO player_weekly_advanced_metrics VALUES"
                   " ('1001', 2025, ?, 'RB', 90.0, 1.0, 0, 0, 10, 5, 4)",
                   (wk,))
        db.execute("INSERT INTO player_weekly_metrics VALUES"
                   " ('1001', 2025, ?, 'RB')", (wk,))
    # Player 9999 (NOT in the index): one 2026 game with a 500.0 total
    # that would top the board if unresolved rows survived the read.
    db.execute("INSERT INTO player_weekly_advanced_metrics VALUES"
               " ('9999', 2026, 1, 'WR', 500.0, 1.0, 0, 0, 0, 30, 20)")
    db.execute("INSERT INTO player_weekly_metrics VALUES"
               " ('9999', 2026, 1, 'WR')")
    return db


def _patch_derived(monkeypatch, metrics, db):
    @contextlib.contextmanager
    def conn():
        yield _SqliteConn(db)

    monkeypatch.setattr(metrics, "get_conn", conn)
    monkeypatch.setattr(metrics, "init_weekly_advanced_metrics_db",
                        lambda: None)
    import utils.utils as uu
    monkeypatch.setattr(uu, "load_players_index", lambda: {
        "1001": {"name": "Scoped Back", "team": "BUF"},
    })


def test_derived_leaderboard_unscoped_call_uses_latest_season(monkeypatch):
    import data_building.advanced_metrics as metrics
    _patch_derived(monkeypatch, metrics, _derived_db())

    rows = metrics.get_metric_leaderboard("expected_ppr_per_game", limit=25)
    # The unresolved 500.0/G row is gone; only the resolved player rows.
    assert [r["player_id"] for r in rows] == ["1001"]
    # Scoped to 2026 (the latest season), not the 62.0/G career sum.
    assert rows[0]["value"] == pytest.approx(20.0)
    assert rows[0]["games"] == 2
    assert rows[0]["season"] == 2026


def test_derived_leaderboard_explicit_season_still_scopes(monkeypatch):
    import data_building.advanced_metrics as metrics
    _patch_derived(monkeypatch, metrics, _derived_db())

    rows = metrics.get_adv_weekly_range_leaderboard(
        "expected_ppr_per_game", season=2025, limit=25)
    assert [r["player_id"] for r in rows] == ["1001"]
    assert rows[0]["value"] == pytest.approx(90.0)
    assert rows[0]["games"] == 3


def test_metrics_page_serves_ssr_section(offline_client):
    html = _html(offline_client, "/metrics")
    assert "What these advanced metrics mean" in html


# ── Contact + byline ────────────────────────────────────────────────────────

def test_contact_body_prints_plain_mailto(offline_client):
    html = _html(offline_client, "/contact")
    assert 'write to us at' in html
    assert '<a href="mailto:admin@brfantasy.com">admin@brfantasy.com</a>' in html


def test_guide_byline_names_founder_and_author_block(offline_client):
    html = _html(offline_client, "/guides/dynasty-offseason-calendar")
    assert "founder of BR Fantasy" in html
    assert "About the author" in html
    assert "hoodiekj" in html


# ── New + revised guides ────────────────────────────────────────────────────

def test_new_guides_are_long_form():
    from routes.guides_content import GUIDES, guide_word_count

    for slug in ("dynasty-offseason-calendar", "selling-aging-veterans",
                 "rookie-pick-values-offseason"):
        guide = GUIDES[slug]
        assert guide["published"] == "2026-12-24"
        assert guide["updated"] == "2026-12-24"
        assert guide_word_count(guide["body"]) >= 900
        assert guide["body"].count('<h2 class="static-section-title">') >= 5
        assert "highlight-box" in guide["body"]
        assert "—" not in guide["body"]


def test_revised_guides_carry_honest_update_date():
    from routes.guides_content import GUIDES

    for slug in ("buy-low-sell-high", "positional-aging-curves",
                 "dynasty-rebuild-strategy"):
        assert GUIDES[slug]["updated"] == "2026-12-24", slug


def test_new_guides_render(offline_client):
    for slug in ("dynasty-offseason-calendar", "selling-aging-veterans",
                 "rookie-pick-values-offseason"):
        html = _html(offline_client, f"/guides/{slug}")
        assert "In this guide" in html
