"""Guest trust and conversion fixes (2026-12-14 audit, PR B).

- ROS copy: one truth everywhere on the page. Ordered by projected
  points per game over the window span the header names (the span is
  derived from the payload window, never a frozen week count);
  expected games is
  information only and never an ordering input; no PPG or value is
  displayed. The old header claimed a weighted model and an order by
  value over replacement while the footer said the opposite.
- Positional ROS pages carry an explicit empty-state status block
  when the pool is empty, so a guest never gets just an explainer.
- Dynasty trade value chart SSR: the three numbers are labeled
  (PPG / Total Points / Value) in a shared header row, the stamp
  carries the format line, and no-sample rows show dashes with a
  footnote instead of 0.0 / 0.0 or -0.0.
- Pricing cards label Annual vs Monthly prices (the toggle hides one
  at a time, and the save line only applies to annual).
- Guides close with one shared article footer (CTA + next guide);
  the playoff checklist also points at waivers and start/sit, in
  league context only (the waivers board has no unscoped route).
  No SEO metadata labels render as visible page body on guides or
  the trade page.
- Trade calculator guests: the named worked example auto-loads
  (unless the visitor already has a trade) and the default format
  and scoring settings are stated in visible text.
"""
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
DYNASTY = (ROOT / "dashboard_services" / "pages" / "dynasty_pages.py").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
RANKINGS_JS = (ROOT / "static" / "rankings.js").read_text(encoding="utf-8")
TRADE_PAGE = (ROOT / "dashboard_services" / "pages" / "trade_calculator_page.py").read_text(encoding="utf-8")
PAYWALL_CSS = (ROOT / "static" / "paywall.css").read_text(encoding="utf-8")


def _ros_payload(players=None, table=None):
    if players is None:
        players = {
            "rb1": {"ros_ppg": 20.0, "ros_total": 80.0, "ros_games": 4,
                    "ros_sched_rank": 4, "ros_pos_rank": 1},
        }
        table = [{"id": "rb1", "name": "Back One", "team": "DET",
                  "position": "RB"}]
    return ({"players": players,
             "window": {"start_week": 14, "end_week": 17},
             "updated": "December 14, 2026"}, table)


# ── 1. ROS copy: one truth ───────────────────────────────────────────────

@pytest.mark.parametrize("pos", [None, "QB", "RB", "WR", "TE"])
def test_ros_copy_states_the_one_ordering_truth(pos):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _ros_payload()
    body = build_ros_rankings_body(payload, table, position=pos)
    assert "value over replacement" not in body.lower()
    assert "value-over-replacement" not in body.lower()
    assert "weighted model" not in body.lower()
    # No PPG or value column is displayed on the public board.
    assert "<th" in body and "PPG" not in body.split("</thead>")[0]


def test_ros_overall_copy_names_the_order_and_games_rule():
    from dashboard_services.pages.dynasty_pages import (
        _ros_window_span, build_ros_rankings_body)

    payload, table = _ros_payload()
    body = build_ros_rankings_body(payload, table)
    # The span in the copy is whatever the payload window spans
    # (fixture: Weeks 14-17), in both explainer blocks.
    span = _ros_window_span(payload["window"]["start_week"],
                            payload["window"]["end_week"])
    assert f"Weeks {payload['window']['start_week']} to " \
           f"{payload['window']['end_week']}" in body
    assert body.count(f"over {span}") >= 2
    assert "never moves the order" in body or "never an ordering input" in body
    assert "no per-game number and no value is displayed" in body


@pytest.mark.parametrize("start,end,phrase", [
    (14, 17, "the next four weeks"),
    (15, 17, "the next three weeks"),
    (16, 17, "the next two weeks"),
    (17, 17, "the next one week"),
])
def test_ros_copy_span_tracks_the_window(start, end, phrase):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _ros_payload()
    payload["window"] = {"start_week": start, "end_week": end}
    body = build_ros_rankings_body(payload, table)
    assert f"Weeks {start} to {end}" in body
    assert f"projected points per game over {phrase}" in body
    assert f"<strong>per game</strong> over {phrase}" in body
    # No stale count survives anywhere on the page.
    for other in ("the next four weeks", "the next three weeks",
                  "the next two weeks", "the next one week"):
        if other != phrase:
            assert other not in body


# ── 2. Positional ROS empty state ────────────────────────────────────────

def test_ros_position_page_empty_pool_shows_status_block():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, _table = _ros_payload(players={}, table=[])
    body = build_ros_rankings_body(payload, [], position="RB")
    assert 'class="rnk-empty-state"' in body
    assert 'role="status"' in body
    assert "ROS RB rankings are not available right now" in body
    assert 'href="/rankings/rest-of-season"' in body


def test_ros_populated_page_has_no_empty_block():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _ros_payload()
    body = build_ros_rankings_body(payload, table, position="RB")
    assert 'class="rnk-empty-state"' not in body
    assert "Back One" in body


# ── 3. Dynasty chart SSR labels and no-sample rows ───────────────────────

def test_ssr_header_labels_the_three_numbers():
    assert 'class="pr-player-row pr-grid-row pr-ssr-head"' in APP
    for label in ("PPG", "Total Points", "Value"):
        assert label in APP.split("pr-ssr-head")[1].split("for i, p in enumerate")[0]


def test_ssr_no_sample_rows_dash_and_footnote():
    assert "_no_sample" in APP
    assert "pr-ssr-footnote" in APP
    assert "no completed games" in APP
    # The client render carries the same no-sample rule.
    assert "_noSample" in RANKINGS_JS


def test_chart_stamp_carries_format_line():
    assert "1QB dynasty values by default" in APP


# ── 4. Pricing price labels ──────────────────────────────────────────────

def test_pricing_cards_label_annual_and_monthly(offline_client):
    html = offline_client.get("/pricing").get_data(as_text=True)
    cards = html.split("pricing-plan-grid", 1)[1].split("pricing-proof", 1)[0]
    for name in ("Starter", "All-Pro", "Hall of Fame"):
        assert name in cards
    assert '<span class="pp-when">Annual</span>' in cards
    assert '<span class="pp-when">Monthly</span>' in cards
    for cta in ("Choose Starter", "Choose All-Pro", "Choose Hall of Fame"):
        assert cta in cards


def test_paywall_css_hides_save_line_on_monthly():
    assert '.pricing-plan-grid[data-billing="month"] .pp-save' in PAYWALL_CSS
    assert "span.pp-when" in PAYWALL_CSS


# ── 5. Guides footer + no visible metadata ───────────────────────────────

def _visible_text(html: str) -> str:
    text = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", text)


def test_guide_footer_is_one_shared_block_with_next_guide(offline_client):
    html = offline_client.get("/guides/fantasy-playoff-checklist").get_data(as_text=True)
    assert html.count('class="guide-cta"') == 1
    assert '<footer class="guide-article-footer">' in html
    assert 'class="guide-prevnext"' in html
    # The checklist pattern: the ROS pairing sits in the shared footer.
    assert 'href="/rankings/rest-of-season"' in html
    # The waivers board exists only inside a league (there is no unscoped
    # /waivers route), so the public footer must NOT carry the dead
    # unscoped waivers CTA (#3722); it renders only in league context,
    # pointed at the scoped waivers board.
    assert 'href="/waivers?tab=startsit"' not in html
    scoped_html = offline_client.get(
        "/yahoo/2026/1307110/guides/fantasy-playoff-checklist"
    ).get_data(as_text=True)
    assert 'href="/yahoo/2026/1307110/waivers?tab=startsit"' in scoped_html


def test_no_metadata_labels_visible_on_guides_or_trade(offline_client):
    for path in ("/guides/fantasy-playoff-checklist", "/trade"):
        html = offline_client.get(path).get_data(as_text=True)
        visible = _visible_text(html)
        assert "Additional Details" not in visible, path
        assert "Product Variants" not in visible, path


# ── 6. Trade calculator guest sample + settings ──────────────────────────

def test_guest_trade_sample_auto_loads_and_states_settings(offline_client):
    html = offline_client.get("/trade").get_data(as_text=True)
    assert "Ja'Marr Chase for Ashton Jeanty + 2027 1st" in html
    assert "otc-guest-settings-note" in html
    assert "Guest values use Dynasty" in html
    assert "Superflex" in html
    # Auto-load poll is present and respects a visitor's own trade.
    assert "window._loadSampleTrade" in html
    assert "tradeCalc_" in html


def test_sample_block_source_has_the_guard():
    assert "q.get('a')" in TRADE_PAGE or 'q.get("a")' in TRADE_PAGE
    assert "setInterval" in TRADE_PAGE
